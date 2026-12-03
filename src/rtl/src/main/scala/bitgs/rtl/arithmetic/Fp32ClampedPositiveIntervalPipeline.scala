package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, Fill, RegEnable}

/** Exact positive interval check for the clamped finite color domain used by
  * 3DGS blending. Accumulators are zero or normal finite binary32 values and
  * every nonzero DPPA partial has its leading bit at position 46 or 47. These
  * invariants remove general NaN, signed, and subnormal normalization paths
  * while preserving round-to-nearest-even endpoint equality.
  */
final class Fp32ClampedPositiveIntervalPipeline extends Module {
  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val accumulator = Input(UInt(32.W))
    val partialMagnitude = Input(UInt(48.W))
    val remainingMagnitude = Input(UInt(48.W))
    val scaleExponent = Input(SInt(12.W))
    val outputValid = Output(Bool())
    val result = Output(UInt(32.W))
    val intervalClosed = Output(Bool())
  })

  private class OperandStage extends Bundle {
    val productExponent = SInt(13.W)
    val productSignificand = UInt(48.W)
    val accumulatorZero = Bool()
    val accumulatorExponent = SInt(13.W)
    val accumulatorSignificand = UInt(24.W)
    val remainingMagnitude = UInt(48.W)
    val scaleExponent = SInt(13.W)
  }

  private class AlignedStage extends Bundle {
    val forceOpen = Bool()
    val exponent = SInt(13.W)
    val lowerMagnitude = UInt(52.W)
    val upperMagnitude = UInt(52.W)
  }

  private class NormalizedStage extends Bundle {
    val forceOpen = Bool()
    val lowerExponent = SInt(13.W)
    val lowerSignificand = UInt(27.W)
    val upperExponent = SInt(13.W)
    val upperSignificand = UInt(27.W)
  }

  private val accumulatorExponentField = io.accumulator(30, 23)
  private val accumulatorFraction = io.accumulator(22, 0)
  private val accumulatorZero = !io.accumulator(30, 0).orR
  when(io.inputValid) {
    assert(!io.accumulator(31))
    assert(
      accumulatorZero || (
        accumulatorExponentField =/= 0.U &&
          !accumulatorExponentField.andR
      ),
    )
    assert(io.partialMagnitude(47, 46).orR)
  }

  private val productHasBit47 = io.partialMagnitude(47)
  private val productSignificand = Mux(
    productHasBit47,
    io.partialMagnitude,
    (io.partialMagnitude << 1)(47, 0),
  )
  private val productExponent = io.scaleExponent +
    Mux(productHasBit47, 47.S, 46.S)
  private val accumulatorSignificand = Mux(
    accumulatorZero,
    0.U,
    Cat(1.U(1.W), accumulatorFraction),
  )
  private val accumulatorExponent =
    accumulatorExponentField.zext - 127.S
  private val remainingCapacity = ~io.partialMagnitude
  private val boundedRemaining = Mux(
    io.remainingMagnitude > remainingCapacity,
    remainingCapacity,
    io.remainingMagnitude,
  )

  private val operandStage = RegEnable({
    val next = Wire(new OperandStage)
    next.productExponent := productExponent
    next.productSignificand := productSignificand
    next.accumulatorZero := accumulatorZero
    next.accumulatorExponent := accumulatorExponent
    next.accumulatorSignificand := accumulatorSignificand
    next.remainingMagnitude := boundedRemaining
    next.scaleExponent := io.scaleExponent
    next
  }, io.inputValid)
  private val operandValid = RegNext(io.inputValid, false.B)

  private val extendedProduct = Cat(operandStage.productSignificand, 0.U(3.W))
  private val extendedAccumulator = Cat(
    operandStage.accumulatorSignificand,
    0.U(27.W),
  )
  private val productLarger = operandStage.accumulatorZero ||
    operandStage.productExponent > operandStage.accumulatorExponent || (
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
  private val smallZero = productLarger && operandStage.accumulatorZero
  private val exponentDifferenceSigned = largeExponent - smallExponent
  private val exponentDifference = Mux(
    smallZero,
    0.U,
    Mux(
      exponentDifferenceSigned > 51.S,
      51.U,
      exponentDifferenceSigned.asUInt,
    ),
  )
  private val shiftedSmall = smallMagnitude >> exponentDifference
  private val lostMagnitudeMask = Fill(48, 1.U(1.W)) >>
    (51.U(6.W) - exponentDifference(5, 0))
  private val smallSticky = !smallZero && (
    (smallMagnitude(50, 3) & lostMagnitudeMask).orR ||
      exponentDifferenceSigned > 51.S
  )
  private val alignedSmall = Cat(
    shiftedSmall(50, 1),
    shiftedSmall(0) || smallSticky,
  )
  private val lowerMagnitude = largeMagnitude +& alignedSmall

  private val remainingCoordinateExponent = operandStage.scaleExponent + 47.S
  private val remainingShiftSigned = largeExponent - remainingCoordinateExponent
  when(operandValid && operandStage.remainingMagnitude.orR) {
    assert(remainingShiftSigned >= (-1).S)
  }
  private val remainingRightShift = Mux(
    remainingShiftSigned > 51.S,
    51.U,
    Mux(remainingShiftSigned < 0.S, 0.U, remainingShiftSigned.asUInt),
  )
  private val extendedRemaining = Cat(operandStage.remainingMagnitude, 0.U(3.W))
  private val shiftedRemaining = extendedRemaining >> remainingRightShift
  private val lostRemainingMask = Fill(48, 1.U(1.W)) >>
    (51.U(6.W) - remainingRightShift(5, 0))
  private val remainingSticky = (
    (extendedRemaining(50, 3) & lostRemainingMask).orR ||
      remainingShiftSigned > 51.S
  ) && operandStage.remainingMagnitude.orR
  private val alignedRemainingRight = Cat(
    0.U(1.W),
    shiftedRemaining(50, 1),
    shiftedRemaining(0) || remainingSticky,
  )
  private val alignedRemainingLeft = (
    Cat(0.U(1.W), extendedRemaining) << 1
  )(51, 0)
  private val alignedRemaining = Mux(
    remainingShiftSigned < 0.S,
    alignedRemainingLeft,
    alignedRemainingRight,
  )
  private val upperMagnitudeWide = lowerMagnitude +& alignedRemaining

  private val alignedStage = RegEnable({
    val next = Wire(new AlignedStage)
    next.forceOpen := upperMagnitudeWide(52)
    next.exponent := largeExponent
    next.lowerMagnitude := lowerMagnitude
    next.upperMagnitude := upperMagnitudeWide(51, 0)
    next
  }, operandValid)
  private val alignedValid = RegNext(operandValid, false.B)

  private def normalize(magnitude: UInt): (SInt, UInt) = {
    val carry = magnitude(51)
    val normalizedExponent = alignedStage.exponent + carry.asUInt.zext
    val significand = Mux(
      carry,
      Cat(magnitude(51, 28), magnitude(27), magnitude(26), magnitude(25, 0).orR),
      Cat(magnitude(50, 27), magnitude(26), magnitude(25), magnitude(24, 0).orR),
    )
    (normalizedExponent, significand)
  }

  private val (lowerExponent, lowerSignificand) =
    normalize(alignedStage.lowerMagnitude)
  private val (upperExponent, upperSignificand) =
    normalize(alignedStage.upperMagnitude)
  private val normalRange = lowerExponent >= (-126).S &&
    upperExponent >= (-126).S

  private val normalizedStage = RegEnable({
    val next = Wire(new NormalizedStage)
    next.forceOpen := alignedStage.forceOpen || !normalRange
    next.lowerExponent := lowerExponent
    next.lowerSignificand := lowerSignificand
    next.upperExponent := upperExponent
    next.upperSignificand := upperSignificand
    next
  }, alignedValid)
  private val normalizedValid = RegNext(alignedValid, false.B)

  private def roundNormal(exponent: SInt, significand: UInt): UInt = {
    val increment = significand(2) && (
      significand(1) || significand(0) || significand(3)
    )
    val rounded = significand(26, 3) +& increment
    val overflow = rounded(24)
    val biasedExponent = exponent + overflow.asUInt.zext + 127.S
    val fraction = Mux(overflow, 0.U(23.W), rounded(22, 0))
    Mux(
      biasedExponent >= 255.S,
      "h7f800000".U(32.W),
      Cat(0.U(1.W), biasedExponent.asUInt(7, 0), fraction),
    )
  }

  private val lowerResult = roundNormal(
    normalizedStage.lowerExponent,
    normalizedStage.lowerSignificand,
  )
  private val upperResult = roundNormal(
    normalizedStage.upperExponent,
    normalizedStage.upperSignificand,
  )

  io.outputValid := RegNext(normalizedValid, false.B)
  io.result := RegEnable(lowerResult, normalizedValid)
  io.intervalClosed := RegEnable(
    !normalizedStage.forceOpen && lowerResult === upperResult,
    normalizedValid,
  )
}
