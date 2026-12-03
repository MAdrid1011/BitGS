package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, Fill, MuxCase, RegEnable}

/** Fused binary32 accumulation of a signed UInt48 scaled by a power of two.
  *
  * The integer operand remains exact until the final binary32 rounding. This
  * lets the DPPA test interval endpoints and retire the final diagonal with
  * the same datapath, without a separate full-width multiplier or FMA.
  */
final class Fp32ScaledUInt48AddPipeline extends Module {
  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val accumulator = Input(UInt(32.W))
    val magnitude = Input(UInt(48.W))
    val scaleExponent = Input(SInt(12.W))
    val sign = Input(Bool())
    val outputValid = Output(Bool())
    val result = Output(UInt(32.W))
  })

  private val canonicalNaN = "h7fc00000".U(32.W)

  private class OperandStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val productSign = Bool()
    val productExponent = SInt(13.W)
    val productSignificand = UInt(48.W)
    val accumulatorSign = Bool()
    val accumulatorExponent = SInt(13.W)
    val accumulatorSignificand = UInt(24.W)
  }

  private class AlignedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(13.W)
    val magnitude = UInt(52.W)
  }

  private class NormalizedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(13.W)
    val significand = UInt(27.W)
    val zero = Bool()
  }

  private def exponent(value: UInt): UInt = value(30, 23)
  private def fraction(value: UInt): UInt = value(22, 0)
  private def isNaN(value: UInt): Bool = exponent(value).andR && fraction(value).orR
  private def isInfinity(value: UInt): Bool = exponent(value).andR && !fraction(value).orR

  private val accumulatorRawSignificand = Cat(
    exponent(io.accumulator) =/= 0.U,
    fraction(io.accumulator),
  )
  private val accumulatorLeadingZeros = ArithmeticShift.leadingZeros(
    accumulatorRawSignificand,
  )
  private val accumulatorSignificand = ArithmeticShift.leftTruncate(
    accumulatorRawSignificand,
    accumulatorLeadingZeros,
  )
  private val accumulatorEffectiveExponent = Mux(
    exponent(io.accumulator) === 0.U,
    1.U,
    exponent(io.accumulator),
  )
  private val accumulatorExponent = accumulatorEffectiveExponent.zext -
    accumulatorLeadingZeros.zext - 127.S

  private val productLeadingZeros = ArithmeticShift.leadingZeros(io.magnitude)
  private val productSignificand = ArithmeticShift.leftTruncate(
    io.magnitude,
    productLeadingZeros,
  )
  private val productExponent = io.scaleExponent +
    (47.S - productLeadingZeros.zext)
  private val special = isNaN(io.accumulator) || isInfinity(io.accumulator) ||
    !io.magnitude.orR
  private val specialResult = MuxCase(0.U(32.W), Seq(
    isNaN(io.accumulator) -> canonicalNaN,
    isInfinity(io.accumulator) -> io.accumulator,
    !io.magnitude.orR -> io.accumulator,
  ))

  private val operandStage = RegEnable({
    val next = Wire(new OperandStage)
    next.special := special
    next.specialResult := specialResult
    next.productSign := io.sign
    next.productExponent := productExponent
    next.productSignificand := productSignificand
    next.accumulatorSign := io.accumulator(31)
    next.accumulatorExponent := accumulatorExponent
    next.accumulatorSignificand := accumulatorSignificand
    next
  }, io.inputValid)
  private val operandValid = RegNext(io.inputValid, false.B)

  private val extendedProduct = Cat(operandStage.productSignificand, 0.U(3.W))
  private val extendedAccumulator = Cat(
    operandStage.accumulatorSignificand,
    0.U(27.W),
  )
  private val productLarger = operandStage.productExponent >
    operandStage.accumulatorExponent || (
    operandStage.productExponent === operandStage.accumulatorExponent &&
      extendedProduct >= extendedAccumulator
  )
  private val largeExponent = Mux(
    productLarger,
    operandStage.productExponent,
    operandStage.accumulatorExponent,
  )
  private val smallExponent = Mux(
    productLarger,
    operandStage.accumulatorExponent,
    operandStage.productExponent,
  )
  private val largeMagnitude = Mux(
    productLarger,
    extendedProduct,
    extendedAccumulator,
  )
  private val smallMagnitude = Mux(
    productLarger,
    extendedAccumulator,
    extendedProduct,
  )
  private val largeSign = Mux(
    productLarger,
    operandStage.productSign,
    operandStage.accumulatorSign,
  )
  private val smallSign = Mux(
    productLarger,
    operandStage.accumulatorSign,
    operandStage.productSign,
  )
  private val exponentDifferenceSigned = largeExponent - smallExponent
  private val exponentDifference = Mux(
    exponentDifferenceSigned > 51.S,
    51.U,
    exponentDifferenceSigned.asUInt,
  )
  private val shiftedSmall = smallMagnitude >> exponentDifference
  private val lostMagnitudeMask = Fill(48, 1.U(1.W)) >>
    (51.U(6.W) - exponentDifference(5, 0))
  private val sticky = (smallMagnitude(50, 3) & lostMagnitudeMask).orR ||
    exponentDifferenceSigned > 51.S
  private val alignedSmall = Cat(shiftedSmall(50, 1), shiftedSmall(0) || sticky)
  private val combinedMagnitude = Mux(
    largeSign === smallSign,
    largeMagnitude +& alignedSmall,
    Cat(0.U(1.W), largeMagnitude - alignedSmall),
  )

  private val alignedStage = RegEnable({
    val next = Wire(new AlignedStage)
    next.special := operandStage.special
    next.specialResult := operandStage.specialResult
    next.sign := largeSign
    next.exponent := largeExponent
    next.magnitude := combinedMagnitude
    next
  }, operandValid)
  private val alignedValid = RegNext(operandValid, false.B)

  private val magnitudeZero = !alignedStage.magnitude.orR
  private val carry = alignedStage.magnitude(51)
  private val leadingZeros = ArithmeticShift.leadingZeros(alignedStage.magnitude(50, 0))
  private val shiftedMagnitude = ArithmeticShift.leftTruncate(
    alignedStage.magnitude(50, 0),
    leadingZeros,
  )
  private val carrySignificand = Cat(
    alignedStage.magnitude(51, 28),
    alignedStage.magnitude(27),
    alignedStage.magnitude(26),
    alignedStage.magnitude(25, 0).orR,
  )
  private val shiftedSignificand = Cat(
    shiftedMagnitude(50, 27),
    shiftedMagnitude(26),
    shiftedMagnitude(25),
    shiftedMagnitude(24, 0).orR,
  )
  private val normalizedExponent = Mux(
    carry,
    alignedStage.exponent + 1.S,
    alignedStage.exponent - leadingZeros.zext,
  )
  private val normalSignificand = Mux(carry, carrySignificand, shiftedSignificand)
  private val underflowShiftSigned = (-126).S - normalizedExponent
  private val underflowShift = Mux(
    underflowShiftSigned > 27.S,
    27.U,
    Mux(underflowShiftSigned < 0.S, 0.U, underflowShiftSigned.asUInt),
  )
  private val underflowMask = Fill(27, 1.U(1.W)) >>
    (27.U(5.W) - underflowShift(4, 0))
  private val underflowValue = normalSignificand >> underflowShift
  private val underflowSticky = (normalSignificand & underflowMask).orR ||
    underflowShiftSigned > 27.S
  private val subnormalSignificand = Cat(
    underflowValue(26, 1),
    underflowValue(0) || underflowSticky,
  )
  private val isUnderflow = normalizedExponent < (-126).S

  private val normalizedStage = RegEnable({
    val next = Wire(new NormalizedStage)
    next.special := alignedStage.special
    next.specialResult := alignedStage.specialResult
    next.sign := alignedStage.sign
    next.exponent := Mux(isUnderflow, (-126).S, normalizedExponent)
    next.significand := Mux(isUnderflow, subnormalSignificand, normalSignificand)
    next.zero := magnitudeZero
    next
  }, alignedValid)
  private val normalizedValid = RegNext(alignedValid, false.B)

  private val roundIncrement = normalizedStage.significand(2) && (
    normalizedStage.significand(1) || normalizedStage.significand(0) ||
      normalizedStage.significand(3)
  )
  private val roundedSignificand = normalizedStage.significand(26, 3) +&
    roundIncrement
  private val roundingOverflow = roundedSignificand(24)
  private val roundedExponent = normalizedStage.exponent +
    roundingOverflow.asUInt.zext
  private val subnormalBeforeRounding = normalizedStage.exponent === (-126).S &&
    !normalizedStage.significand(26)
  private val subnormalRoundedToNormal = subnormalBeforeRounding &&
    roundedSignificand(23)
  private val biasedExponent = roundedExponent + 127.S
  private val packedExponent = Mux(
    subnormalBeforeRounding && !subnormalRoundedToNormal,
    0.U,
    biasedExponent.asUInt,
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
