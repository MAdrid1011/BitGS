package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, Fill, MuxCase, RegEnable}

/** Six-stage IEEE-754 binary32 multiplier with nearest-even rounding. */
final class Fp32MultiplyPipeline extends Module {
  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val left = Input(UInt(32.W))
    val right = Input(UInt(32.W))
    val outputValid = Output(Bool())
    val result = Output(UInt(32.W))
  })

  private val canonicalNaN = "h7fc00000".U(32.W)

  private class OperandStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(11.W)
    val leftSignificand = UInt(24.W)
    val rightSignificand = UInt(24.W)
  }

  private class PartialProductStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(11.W)
    val lowLow = UInt(24.W)
    val sumProduct = UInt(26.W)
    val highHigh = UInt(24.W)
  }

  private class CrossProductStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(11.W)
    val lowLow = UInt(24.W)
    val cross = UInt(25.W)
    val highHigh = UInt(24.W)
  }

  private class ProductStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = SInt(11.W)
    val product = UInt(48.W)
  }

  private class NormalizedStage extends Bundle {
    val special = Bool()
    val specialResult = UInt(32.W)
    val sign = Bool()
    val exponent = UInt(9.W)
    val significand = UInt(27.W)
  }

  private def exponent(value: UInt): UInt = value(30, 23)
  private def fraction(value: UInt): UInt = value(22, 0)
  private def isNaN(value: UInt): Bool = exponent(value).andR && fraction(value).orR
  private def isInfinity(value: UInt): Bool = exponent(value).andR && !fraction(value).orR
  private def isZero(value: UInt): Bool = !exponent(value).orR && !fraction(value).orR

  private val resultSign = io.left(31) ^ io.right(31)
  private val leftNaN = isNaN(io.left)
  private val rightNaN = isNaN(io.right)
  private val leftInfinity = isInfinity(io.left)
  private val rightInfinity = isInfinity(io.right)
  private val leftZero = isZero(io.left)
  private val rightZero = isZero(io.right)
  private val invalid = (leftInfinity && rightZero) || (rightInfinity && leftZero)
  private val special = leftNaN || rightNaN || leftInfinity || rightInfinity ||
    leftZero || rightZero
  private val specialResult = MuxCase(0.U(32.W), Seq(
    (leftNaN || rightNaN || invalid) -> canonicalNaN,
    (leftInfinity || rightInfinity) -> Cat(resultSign, "hff".U(8.W), 0.U(23.W)),
    (leftZero || rightZero) -> Cat(resultSign, 0.U(31.W)),
  ))
  private val leftEffectiveExponent = Mux(exponent(io.left) === 0.U, 1.U, exponent(io.left))
  private val rightEffectiveExponent = Mux(
    exponent(io.right) === 0.U,
    1.U,
    exponent(io.right),
  )
  private val leftSignificand = Cat(exponent(io.left) =/= 0.U, fraction(io.left))
  private val rightSignificand = Cat(exponent(io.right) =/= 0.U, fraction(io.right))
  private val leftLeadingZeros = ArithmeticShift.leadingZeros(leftSignificand)
  private val rightLeadingZeros = ArithmeticShift.leadingZeros(rightSignificand)
  private val leftNormalizedSignificand =
    ArithmeticShift.leftTruncate(leftSignificand, leftLeadingZeros)
  private val rightNormalizedSignificand =
    ArithmeticShift.leftTruncate(rightSignificand, rightLeadingZeros)
  private val leftNormalizedExponent =
    leftEffectiveExponent.zext - leftLeadingZeros.zext
  private val rightNormalizedExponent =
    rightEffectiveExponent.zext - rightLeadingZeros.zext

  private val operandStage = RegEnable({
    val next = Wire(new OperandStage)
    next.special := special
    next.specialResult := specialResult
    next.sign := resultSign
    next.exponent := (leftNormalizedExponent +& rightNormalizedExponent) - 127.S
    next.leftSignificand := leftNormalizedSignificand
    next.rightSignificand := rightNormalizedSignificand
    next
  }, io.inputValid)
  private val operandValid = RegNext(io.inputValid, false.B)

  private val partialProductStage = RegEnable({
    val next = Wire(new PartialProductStage)
    val leftLow = operandStage.leftSignificand(11, 0)
    val leftHigh = operandStage.leftSignificand(23, 12)
    val rightLow = operandStage.rightSignificand(11, 0)
    val rightHigh = operandStage.rightSignificand(23, 12)
    val leftSum = leftLow +& leftHigh
    val rightSum = rightLow +& rightHigh
    next.special := operandStage.special
    next.specialResult := operandStage.specialResult
    next.sign := operandStage.sign
    next.exponent := operandStage.exponent
    next.lowLow := leftLow * rightLow
    next.sumProduct := leftSum * rightSum
    next.highHigh := leftHigh * rightHigh
    next
  }, operandValid)
  private val partialProductValid = RegNext(operandValid, false.B)

  private val crossProductStage = RegEnable({
    val next = Wire(new CrossProductStage)
    next.special := partialProductStage.special
    next.specialResult := partialProductStage.specialResult
    next.sign := partialProductStage.sign
    next.exponent := partialProductStage.exponent
    next.lowLow := partialProductStage.lowLow
    next.cross := partialProductStage.sumProduct -
      partialProductStage.lowLow - partialProductStage.highHigh
    next.highHigh := partialProductStage.highHigh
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
    next.sign := crossProductStage.sign
    next.exponent := crossProductStage.exponent
    next.product := combinedProduct(47, 0)
    next
  }, crossProductValid)
  private val productValid = RegNext(crossProductValid, false.B)

  private val upperProduct = productStage.product(47)
  private val normalSignificand = Mux(
    upperProduct,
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
  private val normalExponent = productStage.exponent + upperProduct.asUInt.zext
  private val underflowShiftSigned = 1.S - normalExponent
  private val underflowShift = Mux(
    underflowShiftSigned > 27.S,
    27.U,
    Mux(underflowShiftSigned < 0.S, 0.U, underflowShiftSigned.asUInt),
  )
  private val underflowMask =
    Fill(27, 1.U(1.W)) >> (27.U(5.W) - underflowShift(4, 0))
  private val shiftedSignificand = normalSignificand >> underflowShift
  private val underflowSticky = (normalSignificand & underflowMask).orR ||
    underflowShiftSigned > 27.S
  private val subnormalSignificand = Cat(
    shiftedSignificand(26, 1),
    shiftedSignificand(0) || underflowSticky,
  )
  private val isUnderflow = normalExponent <= 0.S

  private val normalizedStage = RegEnable({
    val next = Wire(new NormalizedStage)
    next.special := productStage.special
    next.specialResult := productStage.specialResult
    next.sign := productStage.sign
    next.exponent := Mux(isUnderflow, 1.U, normalExponent.asUInt)
    next.significand := Mux(isUnderflow, subnormalSignificand, normalSignificand)
    next
  }, productValid)
  private val normalizedValid = RegNext(productValid, false.B)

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
    packedExponent >= 255.U,
    Cat(normalizedStage.sign, "hff".U(8.W), 0.U(23.W)),
    Cat(normalizedStage.sign, packedExponent(7, 0), packedFraction),
  )
  private val roundedResult = Mux(
    normalizedStage.special,
    normalizedStage.specialResult,
    finiteResult,
  )

  io.outputValid := RegNext(normalizedValid, false.B)
  io.result := RegEnable(roundedResult, normalizedValid)
}
