package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, Fill, MuxCase, RegEnable}

/** Seven-stage IEEE-754 binary32 fused multiply-add with one final rounding.
  * The aligned product tap performs binary32 rounding from the same exact
  * 24x24 product and therefore does not duplicate the multiplier fabric.
  */
final class Fp32FmaPipeline extends Module {
  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val accumulator = Input(UInt(32.W))
    val left = Input(UInt(32.W))
    val right = Input(UInt(32.W))
    val outputValid = Output(Bool())
    val result = Output(UInt(32.W))
    val productResult = Output(UInt(32.W))
  })

  private val canonicalNaN = "h7fc00000".U(32.W)

  private class OperandStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val productSign = Bool()
    val productExponent = SInt(12.W)
    val leftSignificand = UInt(24.W)
    val rightSignificand = UInt(24.W)
    val accumulatorSign = Bool()
    val accumulatorExponent = SInt(12.W)
    val accumulatorSignificand = UInt(24.W)
    val productSpecial = Bool()
    val productSpecialResult = UInt(32.W)
  }

  private class PartialProductStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val productSign = Bool()
    val productExponent = SInt(12.W)
    val lowLow = UInt(24.W)
    val lowHigh = UInt(24.W)
    val highLow = UInt(24.W)
    val highHigh = UInt(24.W)
    val accumulatorSign = Bool()
    val accumulatorExponent = SInt(12.W)
    val accumulatorSignificand = UInt(24.W)
    val productSpecial = Bool()
    val productSpecialResult = UInt(32.W)
  }

  private class CrossProductStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val productSign = Bool()
    val productExponent = SInt(12.W)
    val lowLow = UInt(24.W)
    val cross = UInt(25.W)
    val highHigh = UInt(24.W)
    val accumulatorSign = Bool()
    val accumulatorExponent = SInt(12.W)
    val accumulatorSignificand = UInt(24.W)
    val productSpecial = Bool()
    val productSpecialResult = UInt(32.W)
  }

  private class ProductStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val productSign = Bool()
    val productExponent = SInt(12.W)
    val product = UInt(48.W)
    val accumulatorSign = Bool()
    val accumulatorExponent = SInt(12.W)
    val accumulatorSignificand = UInt(24.W)
    val productSpecial = Bool()
    val productSpecialResult = UInt(32.W)
  }

  private class AlignedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(12.W)
    val magnitude = UInt(52.W)
  }

  private class NormalizedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(12.W)
    val significand = UInt(27.W)
    val zero = Bool()
  }

  private class ProductNormalizedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(12.W)
    val significand = UInt(27.W)
  }

  private def exponent(value: UInt): UInt = value(30, 23)
  private def fraction(value: UInt): UInt = value(22, 0)
  private def isNaN(value: UInt): Bool = exponent(value).andR && fraction(value).orR
  private def isInfinity(value: UInt): Bool = exponent(value).andR && !fraction(value).orR
  private def isZero(value: UInt): Bool = !exponent(value).orR && !fraction(value).orR

  private def normalizedSignificand(value: UInt): (UInt, SInt) = {
    val significand = Cat(exponent(value) =/= 0.U, fraction(value))
    val leadingZeros = ArithmeticShift.leadingZeros(significand)
    val normalized = ArithmeticShift.leftTruncate(significand, leadingZeros)
    val effectiveExponent = Mux(exponent(value) === 0.U, 1.U, exponent(value))
    val unbiased = effectiveExponent.zext - leadingZeros.zext - 127.S
    (normalized, unbiased)
  }

  private val (leftSignificand, leftExponent) = normalizedSignificand(io.left)
  private val (rightSignificand, rightExponent) = normalizedSignificand(io.right)
  private val (accumulatorSignificand, accumulatorExponent) =
    normalizedSignificand(io.accumulator)
  private val productSign = io.left(31) ^ io.right(31)
  private val productInfinity = isInfinity(io.left) || isInfinity(io.right)
  private val productZero = isZero(io.left) || isZero(io.right)
  private val invalidProduct = productInfinity && productZero
  private val productSpecial = isNaN(io.left) || isNaN(io.right) ||
    invalidProduct || productInfinity || productZero
  private val productSpecialResult = MuxCase(0.U(32.W), Seq(
    (isNaN(io.left) || isNaN(io.right) || invalidProduct) -> canonicalNaN,
    productInfinity -> Cat(productSign, "hff".U(8.W), 0.U(23.W)),
    productZero -> Cat(productSign, 0.U(31.W)),
  ))
  private val invalidInfinity = productInfinity && isInfinity(io.accumulator) &&
    productSign =/= io.accumulator(31)
  private val special = isNaN(io.left) || isNaN(io.right) || isNaN(io.accumulator) ||
    invalidProduct || invalidInfinity || productInfinity || isInfinity(io.accumulator) ||
    productZero
  private val specialResult = MuxCase(0.U(32.W), Seq(
    (isNaN(io.left) || isNaN(io.right) || isNaN(io.accumulator) ||
      invalidProduct || invalidInfinity) -> canonicalNaN,
    productInfinity -> Cat(productSign, "hff".U(8.W), 0.U(23.W)),
    isInfinity(io.accumulator) -> io.accumulator,
    productZero -> io.accumulator,
  ))

  private val operandStage = RegEnable({
    val next = Wire(new OperandStage)
    next.special := special
    next.specialResult := specialResult
    next.productSign := productSign
    next.productExponent := leftExponent +& rightExponent
    next.leftSignificand := leftSignificand
    next.rightSignificand := rightSignificand
    next.accumulatorSign := io.accumulator(31)
    next.accumulatorExponent := accumulatorExponent
    next.accumulatorSignificand := accumulatorSignificand
    next.productSpecial := productSpecial
    next.productSpecialResult := productSpecialResult
    next
  }, io.inputValid)
  private val operandValid = RegNext(io.inputValid, false.B)

  private val partialProductStage = RegEnable({
    val next = Wire(new PartialProductStage)
    val leftLow = operandStage.leftSignificand(11, 0)
    val leftHigh = operandStage.leftSignificand(23, 12)
    val rightLow = operandStage.rightSignificand(11, 0)
    val rightHigh = operandStage.rightSignificand(23, 12)
    next.special := operandStage.special
    next.specialResult := operandStage.specialResult
    next.productSign := operandStage.productSign
    next.productExponent := operandStage.productExponent
    next.lowLow := leftLow * rightLow
    next.lowHigh := leftLow * rightHigh
    next.highLow := leftHigh * rightLow
    next.highHigh := leftHigh * rightHigh
    next.accumulatorSign := operandStage.accumulatorSign
    next.accumulatorExponent := operandStage.accumulatorExponent
    next.accumulatorSignificand := operandStage.accumulatorSignificand
    next.productSpecial := operandStage.productSpecial
    next.productSpecialResult := operandStage.productSpecialResult
    next
  }, operandValid)
  private val partialProductValid = RegNext(operandValid, false.B)

  private val crossProductStage = RegEnable({
    val next = Wire(new CrossProductStage)
    next.special := partialProductStage.special
    next.specialResult := partialProductStage.specialResult
    next.productSign := partialProductStage.productSign
    next.productExponent := partialProductStage.productExponent
    next.lowLow := partialProductStage.lowLow
    next.cross := partialProductStage.lowHigh +& partialProductStage.highLow
    next.highHigh := partialProductStage.highHigh
    next.accumulatorSign := partialProductStage.accumulatorSign
    next.accumulatorExponent := partialProductStage.accumulatorExponent
    next.accumulatorSignificand := partialProductStage.accumulatorSignificand
    next.productSpecial := partialProductStage.productSpecial
    next.productSpecialResult := partialProductStage.productSpecialResult
    next
  }, partialProductValid)
  private val crossProductValid = RegNext(partialProductValid, false.B)

  private val lowExtended = Cat(0.U(24.W), crossProductStage.lowLow)
  private val crossExtended = Cat(0.U(11.W), crossProductStage.cross, 0.U(12.W))
  private val highExtended = Cat(crossProductStage.highHigh, 0.U(24.W))
  private val combinedProduct = lowExtended +& crossExtended +& highExtended
  private val productStage = RegEnable({
    val next = Wire(new ProductStage)
    next.special := crossProductStage.special
    next.specialResult := crossProductStage.specialResult
    next.productSign := crossProductStage.productSign
    next.productExponent := crossProductStage.productExponent
    next.product := combinedProduct(47, 0)
    next.accumulatorSign := crossProductStage.accumulatorSign
    next.accumulatorExponent := crossProductStage.accumulatorExponent
    next.accumulatorSignificand := crossProductStage.accumulatorSignificand
    next.productSpecial := crossProductStage.productSpecial
    next.productSpecialResult := crossProductStage.productSpecialResult
    next
  }, crossProductValid)
  private val productValid = RegNext(crossProductValid, false.B)

  /** The GCU needs both T*alpha and T-T*alpha.  This rounding path reuses the
    * exact 24x24 product already formed for the FMA instead of instantiating a
    * second floating-point multiplier.  One final register aligns both outputs
    * to the fixed seven-cycle FMA latency.
    */
  private val roundedProductUpper = productStage.product(47)
  private val productNormalSignificand = Mux(
    roundedProductUpper,
    Cat(
      productStage.product(47, 24),
      productStage.product(23),
      productStage.product(22),
      productStage.product(21, 0).orR,
    ),
    Cat(
      productStage.product(46, 23),
      productStage.product(22),
      productStage.product(21),
      productStage.product(20, 0).orR,
    ),
  )
  private val productNormalExponent =
    productStage.productExponent + roundedProductUpper.asUInt.zext
  private val productUnderflowShiftSigned = (-126).S - productNormalExponent
  private val productUnderflowShift = Mux(
    productUnderflowShiftSigned > 27.S,
    27.U,
    Mux(
      productUnderflowShiftSigned < 0.S,
      0.U,
      productUnderflowShiftSigned.asUInt,
    ),
  )
  private val productUnderflowMask = Fill(27, 1.U(1.W)) >>
    (27.U(5.W) - productUnderflowShift(4, 0))
  private val productShiftedSignificand =
    productNormalSignificand >> productUnderflowShift
  private val productUnderflowSticky =
    (productNormalSignificand & productUnderflowMask).orR ||
      productUnderflowShiftSigned > 27.S
  private val productSubnormalSignificand = Cat(
    productShiftedSignificand(26, 1),
    productShiftedSignificand(0) || productUnderflowSticky,
  )
  private val productIsUnderflow = productNormalExponent < (-126).S
  private val productNormalizedStage = RegEnable({
    val next = Wire(new ProductNormalizedStage)
    next.special := productStage.productSpecial
    next.specialResult := productStage.productSpecialResult
    next.sign := productStage.productSign
    next.exponent := Mux(productIsUnderflow, (-126).S, productNormalExponent)
    next.significand := Mux(
      productIsUnderflow,
      productSubnormalSignificand,
      productNormalSignificand,
    )
    next
  }, productValid)
  private val productNormalizedValid = RegNext(productValid, false.B)

  private val productRoundIncrement = productNormalizedStage.significand(2) && (
    productNormalizedStage.significand(1) ||
      productNormalizedStage.significand(0) ||
      productNormalizedStage.significand(3)
  )
  private val productRoundedSignificand =
    productNormalizedStage.significand(26, 3) +& productRoundIncrement
  private val productRoundingOverflow = productRoundedSignificand(24)
  private val productRoundedExponent = productNormalizedStage.exponent +
    productRoundingOverflow.asUInt.zext
  private val productSubnormalBeforeRounding =
    productNormalizedStage.exponent === (-126).S &&
      !productNormalizedStage.significand(26)
  private val productSubnormalRoundedToNormal =
    productSubnormalBeforeRounding && productRoundedSignificand(23)
  private val productBiasedExponent = productRoundedExponent + 127.S
  private val productPackedExponent = Mux(
    productSubnormalBeforeRounding && !productSubnormalRoundedToNormal,
    0.U,
    productBiasedExponent.asUInt,
  )
  private val productPackedFraction = Mux(
    productRoundingOverflow,
    0.U(23.W),
    productRoundedSignificand(22, 0),
  )
  private val productFiniteResult = Mux(
    productPackedExponent >= 255.U,
    Cat(productNormalizedStage.sign, "hff".U(8.W), 0.U(23.W)),
    Cat(
      productNormalizedStage.sign,
      productPackedExponent(7, 0),
      productPackedFraction,
    ),
  )
  private val productRoundedResult = Mux(
    productNormalizedStage.special,
    productNormalizedStage.specialResult,
    productFiniteResult,
  )
  private val alignedProductResult = RegEnable(
    productRoundedResult,
    productNormalizedValid,
  )
  private val alignedProductValid = RegNext(productNormalizedValid, false.B)

  private val productUpper = productStage.product(47)
  private val normalizedProduct = Mux(
    productUpper,
    productStage.product,
    (productStage.product << 1)(47, 0),
  )
  private val normalizedProductExponent =
    productStage.productExponent + productUpper.asUInt.zext
  private val extendedProduct = Cat(normalizedProduct, 0.U(3.W))
  private val extendedAccumulator = Cat(
    productStage.accumulatorSignificand,
    0.U(27.W),
  )
  private val productLarger = normalizedProductExponent > productStage.accumulatorExponent ||
    (normalizedProductExponent === productStage.accumulatorExponent &&
      extendedProduct >= extendedAccumulator)
  private val largeExponent = Mux(
    productLarger,
    normalizedProductExponent,
    productStage.accumulatorExponent,
  )
  private val smallExponent = Mux(
    productLarger,
    productStage.accumulatorExponent,
    normalizedProductExponent,
  )
  private val largeMagnitude = Mux(productLarger, extendedProduct, extendedAccumulator)
  private val smallMagnitude = Mux(productLarger, extendedAccumulator, extendedProduct)
  private val largeSign = Mux(
    productLarger,
    productStage.productSign,
    productStage.accumulatorSign,
  )
  private val smallSign = Mux(
    productLarger,
    productStage.accumulatorSign,
    productStage.productSign,
  )
  private val exponentDifferenceSigned = largeExponent - smallExponent
  private val exponentDifference = Mux(
    exponentDifferenceSigned > 51.S,
    51.U,
    exponentDifferenceSigned.asUInt,
  )
  private val shiftedSmall = smallMagnitude >> exponentDifference
  private val lostMagnitudeMask =
    Fill(48, 1.U(1.W)) >> (51.U(6.W) - exponentDifference(5, 0))
  private val sticky =
    (smallMagnitude(50, 3) & lostMagnitudeMask).orR || exponentDifferenceSigned > 51.S
  private val alignedSmall = Cat(shiftedSmall(50, 1), shiftedSmall(0) || sticky)
  private val addMagnitudes = largeSign === smallSign
  private val combinedMagnitude = Mux(
    addMagnitudes,
    largeMagnitude +& alignedSmall,
    Cat(0.U(1.W), largeMagnitude - alignedSmall),
  )

  private val alignedStage = RegEnable({
    val next = Wire(new AlignedStage)
    next.special := productStage.special
    next.specialResult := productStage.specialResult
    next.sign := largeSign
    next.exponent := largeExponent
    next.magnitude := combinedMagnitude
    next
  }, productValid)
  private val alignedValid = RegNext(productValid, false.B)

  private val magnitudeZero = !alignedStage.magnitude.orR
  private val carry = alignedStage.magnitude(51)
  private val leadingZeros = ArithmeticShift.leadingZeros(alignedStage.magnitude(50, 0))
  private val shiftedMagnitude =
    ArithmeticShift.leftTruncate(alignedStage.magnitude(50, 0), leadingZeros)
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
  private val underflowMask =
    Fill(27, 1.U(1.W)) >> (27.U(5.W) - underflowShift(4, 0))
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
  private val roundedSignificand = normalizedStage.significand(26, 3) +& roundIncrement
  private val roundingOverflow = roundedSignificand(24)
  private val roundedExponent = normalizedStage.exponent + roundingOverflow.asUInt.zext
  private val subnormalBeforeRounding = normalizedStage.exponent === (-126).S &&
    !normalizedStage.significand(26)
  private val subnormalRoundedToNormal =
    subnormalBeforeRounding && roundedSignificand(23)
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
  io.productResult := RegEnable(alignedProductResult, alignedProductValid)
}
