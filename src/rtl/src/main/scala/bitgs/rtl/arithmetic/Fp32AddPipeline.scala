package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, Fill, MuxCase, RegEnable}

/** Three-stage IEEE-754 binary32 adder/subtractor.
  *
  * The operator implements round-to-nearest-even and handles zero, subnormal,
  * infinity, and NaN encodings. It has one-result-per-cycle throughput and a
  * fixed three-cycle latency, which makes it reusable by GTU, PPU, and CBRU.
  */
final class Fp32AddPipeline extends Module {
  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val left = Input(UInt(32.W))
    val right = Input(UInt(32.W))
    val subtract = Input(Bool())
    val outputValid = Output(Bool())
    val result = Output(UInt(32.W))
  })

  private val canonicalNaN = "h7fc00000".U(32.W)

  private class AlignedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = UInt(9.W)
    val magnitude = UInt(28.W)
  }

  private class NormalizedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = UInt(9.W)
    val significand = UInt(27.W)
    val zero = Bool()
  }

  private def sign(value: UInt): Bool = value(31)
  private def exponent(value: UInt): UInt = value(30, 23)
  private def fraction(value: UInt): UInt = value(22, 0)
  private def isNaN(value: UInt): Bool = exponent(value).andR && fraction(value).orR
  private def isInfinity(value: UInt): Bool = exponent(value).andR && !fraction(value).orR
  private def isZero(value: UInt): Bool = !exponent(value).orR && !fraction(value).orR

  private val rightSign = sign(io.right) ^ io.subtract
  private val rightWithOperationSign = Cat(rightSign, io.right(30, 0))
  private val leftEffectiveExponent = Mux(exponent(io.left) === 0.U, 1.U, exponent(io.left))
  private val rightEffectiveExponent = Mux(
    exponent(io.right) === 0.U,
    1.U,
    exponent(io.right),
  )
  private val leftSignificand = Cat(exponent(io.left) =/= 0.U, fraction(io.left))
  private val rightSignificand = Cat(exponent(io.right) =/= 0.U, fraction(io.right))
  private val leftLarger = leftEffectiveExponent > rightEffectiveExponent ||
    (leftEffectiveExponent === rightEffectiveExponent &&
      leftSignificand >= rightSignificand)
  private val largeExponent = Mux(
    leftLarger,
    leftEffectiveExponent,
    rightEffectiveExponent,
  )
  private val smallExponent = Mux(
    leftLarger,
    rightEffectiveExponent,
    leftEffectiveExponent,
  )
  private val largeSignificand = Mux(leftLarger, leftSignificand, rightSignificand)
  private val smallSignificand = Mux(leftLarger, rightSignificand, leftSignificand)
  private val largeSign = Mux(leftLarger, sign(io.left), rightSign)
  private val smallSign = Mux(leftLarger, rightSign, sign(io.left))
  private val exponentDifference = largeExponent - smallExponent
  private val cappedShift = Mux(exponentDifference > 27.U, 27.U, exponentDifference)
  private val largeExtended = Cat(largeSignificand, 0.U(3.W))
  private val smallExtended = Cat(smallSignificand, 0.U(3.W))
  private val shiftedSmall = smallExtended >> cappedShift
  private val lostSignificandMask =
    Fill(24, 1.U(1.W)) >> (27.U(5.W) - cappedShift(4, 0))
  private val shiftSticky =
    (smallSignificand & lostSignificandMask).orR || exponentDifference > 27.U
  private val alignedSmall = Cat(shiftedSmall(26, 1), shiftedSmall(0) || shiftSticky)
  private val addMagnitudes = largeSign === smallSign
  private val finiteMagnitude = Mux(
    addMagnitudes,
    largeExtended +& alignedSmall,
    largeExtended - alignedSmall,
  )

  private val leftNaN = isNaN(io.left)
  private val rightNaN = isNaN(io.right)
  private val leftInfinity = isInfinity(io.left)
  private val rightInfinity = isInfinity(io.right)
  private val leftZero = isZero(io.left)
  private val rightZero = isZero(io.right)
  private val invalidInfinity = leftInfinity && rightInfinity && sign(io.left) =/= rightSign
  private val zeroResultSign = sign(io.left) && rightSign
  private val special = leftNaN || rightNaN || leftInfinity || rightInfinity ||
    leftZero || rightZero
  private val specialResult = MuxCase(0.U(32.W), Seq(
    (leftNaN || rightNaN || invalidInfinity) -> canonicalNaN,
    leftInfinity -> Cat(sign(io.left), "hff".U(8.W), 0.U(23.W)),
    rightInfinity -> Cat(rightSign, "hff".U(8.W), 0.U(23.W)),
    (leftZero && rightZero) -> Cat(zeroResultSign, 0.U(31.W)),
    leftZero -> rightWithOperationSign,
    rightZero -> io.left,
  ))

  private val alignedStage = RegEnable({
    val next = Wire(new AlignedStage)
    next.special := special
    next.specialResult := specialResult
    next.sign := largeSign
    next.exponent := largeExponent
    next.magnitude := finiteMagnitude
    next
  }, io.inputValid)
  private val alignedValid = RegNext(io.inputValid, false.B)

  private val magnitudeZero = !alignedStage.magnitude.orR
  private val hasCarry = alignedStage.magnitude(27)
  private val leadingZeros = ArithmeticShift.leadingZeros(alignedStage.magnitude(26, 0))
  private val maximumLeftShift = Mux(
    alignedStage.exponent > 1.U,
    alignedStage.exponent - 1.U,
    0.U,
  )
  private val leftShift = Wire(UInt(5.W))
  leftShift := Mux(leadingZeros > maximumLeftShift, maximumLeftShift, leadingZeros)
  private val carrySignificand = Cat(
    alignedStage.magnitude(27, 2),
    alignedStage.magnitude(1) || alignedStage.magnitude(0),
  )
  private val leftNormalizedMagnitude =
    ArithmeticShift.leftTruncate(alignedStage.magnitude(26, 0), leftShift)
  private val normalizedSignificand = Mux(
    hasCarry,
    carrySignificand,
    leftNormalizedMagnitude,
  )
  private val normalizedExponent = Mux(
    hasCarry,
    alignedStage.exponent + 1.U,
    alignedStage.exponent - leftShift,
  )

  private val normalizedStage = RegEnable({
    val next = Wire(new NormalizedStage)
    next.special := alignedStage.special
    next.specialResult := alignedStage.specialResult
    next.sign := alignedStage.sign
    next.exponent := normalizedExponent
    next.significand := normalizedSignificand
    next.zero := magnitudeZero
    next
  }, alignedValid)
  private val normalizedValid = RegNext(alignedValid, false.B)

  private val roundIncrement = normalizedStage.significand(2) && (
    normalizedStage.significand(1) ||
      normalizedStage.significand(0) ||
      normalizedStage.significand(3)
  )
  private val roundedSignificand =
    normalizedStage.significand(26, 3) +& roundIncrement
  private val roundingOverflow = roundedSignificand(24)
  private val roundedExponent = normalizedStage.exponent + roundingOverflow
  private val subnormalBeforeRounding =
    normalizedStage.exponent === 1.U && !normalizedStage.significand(26)
  private val subnormalRoundedToNormal =
    subnormalBeforeRounding && roundedSignificand(23)
  private val packedExponent = Mux(
    subnormalBeforeRounding && !subnormalRoundedToNormal,
    0.U,
    roundedExponent,
  )
  private val packedFraction = Mux(
    roundingOverflow,
    0.U(23.W),
    roundedSignificand(22, 0),
  )
  private val finiteResult = Mux(
    normalizedStage.zero,
    0.U(32.W),
    Mux(
      packedExponent >= 255.U,
      Cat(normalizedStage.sign, "hff".U(8.W), 0.U(23.W)),
      Cat(normalizedStage.sign, packedExponent(7, 0), packedFraction),
    ),
  )
  private val roundedResult = Mux(
    normalizedStage.special,
    normalizedStage.specialResult,
    finiteResult,
  )

  io.outputValid := RegNext(normalizedValid, false.B)
  io.result := RegEnable(roundedResult, normalizedValid)
}
