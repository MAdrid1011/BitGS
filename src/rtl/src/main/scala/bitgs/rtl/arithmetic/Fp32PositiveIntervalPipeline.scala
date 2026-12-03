package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, Fill, MuxCase, RegEnable}

/** Exact binary32 lower endpoint and conservative positive interval test.
  *
  * The DPPA accumulates nonnegative 3DGS visibility-color products.  The
  * partial and remaining magnitudes share one power-of-two scale, so one
  * positive alignment serves both endpoints.  The upper endpoint reuses the
  * aligned lower sum and adds only the remaining bound.  A conservative-open
  * result is used when a zero partial does not establish the production
  * leading-digit invariant; this can delay stopping but cannot change RGB.
  */
final class Fp32PositiveIntervalPipeline extends Module {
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

  private val canonicalNaN = "h7fc00000".U(32.W)

  private class OperandStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val productZero = Bool()
    val productExponent = SInt(13.W)
    val productSignificand = UInt(48.W)
    val accumulatorZero = Bool()
    val accumulatorExponent = SInt(13.W)
    val accumulatorSignificand = UInt(24.W)
    val remainingMagnitude = UInt(48.W)
    val scaleExponent = SInt(13.W)
  }

  private class AlignedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val forceOpen = Bool()
    val exponent = SInt(13.W)
    val lowerMagnitude = UInt(52.W)
    val upperMagnitude = UInt(52.W)
  }

  private class NormalizedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val forceOpen = Bool()
    val lowerExponent = SInt(13.W)
    val lowerSignificand = UInt(27.W)
    val lowerZero = Bool()
    val upperExponent = SInt(13.W)
    val upperSignificand = UInt(27.W)
    val upperZero = Bool()
  }

  private def exponent(value: UInt): UInt = value(30, 23)
  private def fraction(value: UInt): UInt = value(22, 0)
  private def isNaN(value: UInt): Bool = exponent(value).andR && fraction(value).orR
  private def isInfinity(value: UInt): Bool =
    exponent(value).andR && !fraction(value).orR

  when(io.inputValid) {
    assert(!io.accumulator(31), "positive interval accumulator must be nonnegative")
    assert(
      !io.partialMagnitude.orR || io.partialMagnitude(47, 46).orR,
      "nonzero DPPA partial must contain the normalized leading digit",
    )
  }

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

  private val productLeadingZeros = ArithmeticShift.leadingZeros(io.partialMagnitude)
  private val productSignificand = ArithmeticShift.leftTruncate(
    io.partialMagnitude,
    productLeadingZeros,
  )
  private val productExponent = io.scaleExponent +
    (47.S - productLeadingZeros.zext)
  private val remainingCapacity = ~io.partialMagnitude
  private val boundedRemaining = Mux(
    io.remainingMagnitude > remainingCapacity,
    remainingCapacity,
    io.remainingMagnitude,
  )
  private val special = isNaN(io.accumulator) || isInfinity(io.accumulator)
  private val specialResult = MuxCase(0.U(32.W), Seq(
    isNaN(io.accumulator) -> canonicalNaN,
    isInfinity(io.accumulator) -> io.accumulator,
  ))

  private val operandStage = RegEnable({
    val next = Wire(new OperandStage)
    next.special := special
    next.specialResult := specialResult
    next.productZero := !io.partialMagnitude.orR
    next.productExponent := productExponent
    next.productSignificand := productSignificand
    next.accumulatorZero := !accumulatorRawSignificand.orR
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
  private val productLarger = !operandStage.productZero && (
    operandStage.accumulatorZero ||
      operandStage.productExponent > operandStage.accumulatorExponent || (
      operandStage.productExponent === operandStage.accumulatorExponent &&
        extendedProduct >= extendedAccumulator
    )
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
  private val smallZero = Mux(
    productLarger,
    operandStage.accumulatorZero,
    operandStage.productZero,
  )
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

  // A nonzero normalized first diagonal has bit 46 or 47 set.  Therefore the
  // shared-scale remaining bound needs at most one left shift relative to the
  // selected lower-endpoint exponent.
  private val remainingCoordinateExponent = operandStage.scaleExponent + 47.S
  private val remainingShiftSigned = largeExponent - remainingCoordinateExponent
  private val conservativeOpen = operandStage.productZero &&
    operandStage.remainingMagnitude.orR
  when(operandValid && operandStage.remainingMagnitude.orR && !conservativeOpen) {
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
  private val upperOverflow = upperMagnitudeWide(52)

  private val alignedStage = RegEnable({
    val next = Wire(new AlignedStage)
    next.special := operandStage.special
    next.specialResult := operandStage.specialResult
    next.forceOpen := conservativeOpen || upperOverflow
    next.exponent := largeExponent
    next.lowerMagnitude := lowerMagnitude
    next.upperMagnitude := upperMagnitudeWide(51, 0)
    next
  }, operandValid)
  private val alignedValid = RegNext(operandValid, false.B)

  private def normalizePositive(
    magnitude: UInt,
    baseExponent: SInt,
  ): (SInt, UInt, Bool) = {
    val zero = !magnitude.orR
    val carry = magnitude(51)
    val normalExponent = baseExponent + carry.asUInt.zext
    val normalSignificand = Mux(
      carry,
      Cat(magnitude(51, 28), magnitude(27), magnitude(26), magnitude(25, 0).orR),
      Cat(magnitude(50, 27), magnitude(26), magnitude(25), magnitude(24, 0).orR),
    )
    val underflowShiftSigned = (-126).S - normalExponent
    val underflowShift = Mux(
      underflowShiftSigned > 27.S,
      27.U,
      Mux(underflowShiftSigned < 0.S, 0.U, underflowShiftSigned.asUInt),
    )
    val underflowMask = Fill(27, 1.U(1.W)) >>
      (27.U(5.W) - underflowShift(4, 0))
    val underflowValue = normalSignificand >> underflowShift
    val underflowSticky = (normalSignificand & underflowMask).orR ||
      underflowShiftSigned > 27.S
    val subnormalSignificand = Cat(
      underflowValue(26, 1),
      underflowValue(0) || underflowSticky,
    )
    val isUnderflow = normalExponent < (-126).S
    (
      Mux(isUnderflow, (-126).S, normalExponent),
      Mux(isUnderflow, subnormalSignificand, normalSignificand),
      zero,
    )
  }

  when(alignedValid && !alignedStage.special && alignedStage.lowerMagnitude.orR) {
    assert(alignedStage.lowerMagnitude(51, 50).orR)
  }
  when(
    alignedValid && !alignedStage.special && !alignedStage.forceOpen &&
      alignedStage.upperMagnitude.orR,
  ) {
    assert(alignedStage.upperMagnitude(51, 50).orR)
  }

  private val (lowerExponent, lowerSignificand, lowerZero) =
    normalizePositive(alignedStage.lowerMagnitude, alignedStage.exponent)
  private val (upperExponent, upperSignificand, upperZero) =
    normalizePositive(alignedStage.upperMagnitude, alignedStage.exponent)

  private val normalizedStage = RegEnable({
    val next = Wire(new NormalizedStage)
    next.special := alignedStage.special
    next.specialResult := alignedStage.specialResult
    next.forceOpen := alignedStage.forceOpen
    next.lowerExponent := lowerExponent
    next.lowerSignificand := lowerSignificand
    next.lowerZero := lowerZero
    next.upperExponent := upperExponent
    next.upperSignificand := upperSignificand
    next.upperZero := upperZero
    next
  }, alignedValid)
  private val normalizedValid = RegNext(alignedValid, false.B)

  private def roundPositive(
    normalizedExponent: SInt,
    significand: UInt,
    zero: Bool,
  ): UInt = {
    val roundIncrement = significand(2) && (
      significand(1) || significand(0) || significand(3)
    )
    val roundedSignificand = significand(26, 3) +& roundIncrement
    val roundingOverflow = roundedSignificand(24)
    val roundedExponent = normalizedExponent + roundingOverflow.asUInt.zext
    val subnormalBeforeRounding = normalizedExponent === (-126).S &&
      !significand(26)
    val subnormalRoundedToNormal = subnormalBeforeRounding &&
      roundedSignificand(23)
    val biasedExponent = roundedExponent + 127.S
    val packedExponent = Mux(
      subnormalBeforeRounding && !subnormalRoundedToNormal,
      0.U,
      biasedExponent.asUInt,
    )
    val packedFraction = Mux(
      roundingOverflow,
      0.U(23.W),
      roundedSignificand(22, 0),
    )
    Mux(
      zero,
      0.U(32.W),
      Mux(
        packedExponent >= 255.U,
        "h7f800000".U(32.W),
        Cat(0.U(1.W), packedExponent(7, 0), packedFraction),
      ),
    )
  }

  private val lowerFinite = roundPositive(
    normalizedStage.lowerExponent,
    normalizedStage.lowerSignificand,
    normalizedStage.lowerZero,
  )
  private val upperFinite = roundPositive(
    normalizedStage.upperExponent,
    normalizedStage.upperSignificand,
    normalizedStage.upperZero,
  )
  private val lowerResult = Mux(
    normalizedStage.special,
    normalizedStage.specialResult,
    lowerFinite,
  )
  private val upperResult = Mux(
    normalizedStage.special,
    normalizedStage.specialResult,
    upperFinite,
  )
  private val closed = normalizedStage.special || (
    !normalizedStage.forceOpen && lowerResult === upperResult
  )

  io.outputValid := RegNext(normalizedValid, false.B)
  io.result := RegEnable(lowerResult, normalizedValid)
  io.intervalClosed := RegEnable(closed, normalizedValid)
}
