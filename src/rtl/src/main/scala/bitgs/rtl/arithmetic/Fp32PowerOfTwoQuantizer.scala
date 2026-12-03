package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, MuxLookup, PriorityEncoder, Reverse, log2Ceil}

/** Symmetric signed quantization with a shared power-of-two scale.
  *
  * The selected exponent is the smallest e for which
  * `abs(value) <= maxInteger * 2^e`. The correction is rounded to nearest even
  * and the exact binary32 encoding of `correction * 2^e` is returned for the
  * residual update path.
  */
final class Fp32PowerOfTwoQuantizer(maxInteger: Int) extends Module {
  require(maxInteger > 0 && maxInteger < 128)
  private val integerPower = log2Ceil(maxInteger + 1) - 1
  private val threshold = BigInt(maxInteger) << (23 - integerPower)

  val io = IO(new Bundle {
    val value = Input(UInt(32.W))
    val scaleExponent = Output(SInt(10.W))
    val correction = Output(SInt(8.W))
    val correctionFloat = Output(UInt(32.W))
  })

  private val sign = io.value(31)
  private val exponentField = io.value(30, 23)
  private val fraction = io.value(22, 0)
  private val significand = Cat(exponentField =/= 0.U, fraction)
  private val zero = !exponentField.orR && !fraction.orR
  private val leadingZeros = PriorityEncoder(Reverse(significand))
  private val normalizedSignificand = MuxLookup(leadingZeros, significand)(
    (0 to 23).map(amount => amount.U -> (significand << amount)(23, 0)),
  )
  private val unbiasedExponent = Mux(
    exponentField === 0.U,
    (-126).S(10.W) - leadingZeros.zext,
    exponentField.zext - 127.S(10.W),
  )
  private val baseScaleExponent = unbiasedExponent - integerPower.S(10.W)
  private val scaleExponent = baseScaleExponent +
    (normalizedSignificand > threshold.U).asUInt.zext
  private val valueExponentAboveScale = unbiasedExponent - scaleExponent
  private val quantizationShift = 23.S(10.W) - valueExponentAboveScale
  private val shift = quantizationShift.asUInt(4, 0)
  private val truncated = normalizedSignificand >> shift
  private val remainderMask = MuxLookup(shift, 0.U(24.W))(
    (0 to 23).map { amount =>
      amount.U -> (if (amount == 0) 0.U(24.W) else ((BigInt(1) << amount) - 1).U(24.W))
    },
  )
  private val remainder = normalizedSignificand & remainderMask
  private val halfway = MuxLookup(shift, false.B)(
    (1 to 23).map(amount => amount.U -> normalizedSignificand(amount - 1)),
  )
  private val belowHalfwayMask = MuxLookup(shift, 0.U(24.W))(
    (0 to 23).map { amount =>
      amount.U -> (
        if (amount <= 1) 0.U(24.W)
        else ((BigInt(1) << (amount - 1)) - 1).U(24.W)
      )
    },
  )
  private val belowHalfway = (remainder & belowHalfwayMask).orR
  private val roundIncrement = halfway && (belowHalfway || truncated(0))
  private val roundedMagnitude = truncated +& roundIncrement
  private val clampedMagnitudeWide = Mux(
    roundedMagnitude > maxInteger.U,
    maxInteger.U,
    roundedMagnitude,
  )
  private val clampedMagnitude = Wire(UInt(8.W))
  clampedMagnitude := clampedMagnitudeWide
  private val signedCorrection = Wire(SInt(8.W))
  signedCorrection := Mux(sign, -clampedMagnitude.asSInt, clampedMagnitude.asSInt)

  io.scaleExponent := Mux(zero, 0.S, scaleExponent)
  io.correction := Mux(zero, 0.S, signedCorrection)

  private val correctionMagnitude = Wire(UInt(8.W))
  correctionMagnitude := Mux(
    signedCorrection < 0.S,
    (-signedCorrection).asUInt,
    signedCorrection.asUInt,
  )
  private val correctionLeadingZeros = PriorityEncoder(Reverse(correctionMagnitude))
  private val highestBit = 7.U - correctionLeadingZeros
  private val correctionUnbiasedExponent = scaleExponent +& highestBit.zext
  private val normalCorrection = correctionUnbiasedExponent >= (-126).S(11.W)
  private val normalExponentField = correctionUnbiasedExponent + 127.S(11.W)
  private val extendedCorrectionMagnitude = Cat(0.U(16.W), correctionMagnitude)
  private val normalSignificand = MuxLookup(highestBit, 0.U(24.W))(
    (0 to 7).map { bit =>
      bit.U -> (extendedCorrectionMagnitude << (23 - bit))(23, 0)
    },
  )
  private val subnormalShift = scaleExponent +& 149.S(10.W)
  private val subnormalLeftShift = MuxLookup(subnormalShift.asUInt, 0.U(24.W))(
    (0 to 23).map(amount =>
      amount.U -> (extendedCorrectionMagnitude << amount)(23, 0)
    ),
  )
  private val subnormalRightAmount = (-subnormalShift).asUInt
  private val subnormalRightShift = MuxLookup(subnormalRightAmount, 0.U(24.W))(
    (0 to 23).map(amount => amount.U -> (extendedCorrectionMagnitude >> amount)),
  )
  private val subnormalFraction = Mux(
    subnormalShift >= 0.S,
    subnormalLeftShift(22, 0),
    subnormalRightShift(22, 0),
  )
  private val encodedCorrection = Mux(
    normalCorrection,
    Cat(sign, normalExponentField.asUInt(7, 0), normalSignificand(22, 0)),
    Cat(sign, 0.U(8.W), subnormalFraction(22, 0)),
  )
  io.correctionFloat := Mux(zero || correctionMagnitude === 0.U, 0.U, encodedCorrection)
}
