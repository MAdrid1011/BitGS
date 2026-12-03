package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, MuxLookup, PriorityEncoder, Reverse}

/** Quantize one binary32 value using an externally shared power-of-two scale. */
final class Fp32QuantizeWithExponent(emitCorrectionFloat: Boolean = true) extends Module {
  val io = IO(new Bundle {
    val value = Input(UInt(32.W))
    val scaleExponent = Input(SInt(10.W))
    val maximumInteger = Input(UInt(8.W))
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
  private val quantizationShift = 23.S(11.W) -
    (unbiasedExponent - io.scaleExponent)
  private val rightShift = Mux(
    quantizationShift > 25.S,
    25.U,
    Mux(quantizationShift < 0.S, 0.U, quantizationShift.asUInt),
  )
  private val leftShift = Mux(
    quantizationShift < 0.S,
    (-quantizationShift).asUInt,
    0.U,
  )
  private val shiftedRight = normalizedSignificand >> rightShift
  private val extendedNormalizedSignificand = Cat(0.U(8.W), normalizedSignificand)
  private val shiftedLeft = MuxLookup(leftShift, extendedNormalizedSignificand)(
    (0 to 7).map(amount =>
      amount.U -> (extendedNormalizedSignificand << amount)(31, 0)
    ),
  )
  private val halfway = MuxLookup(rightShift, false.B)(
    (1 to 24).map(amount => amount.U -> normalizedSignificand(amount - 1)),
  )
  private val lowerMask = MuxLookup(rightShift, 0.U(24.W))(
    (0 to 24).map { amount =>
      amount.U -> (
        if (amount <= 1) 0.U(24.W)
        else ((BigInt(1) << (amount - 1)) - 1).U(24.W)
      )
    },
  )
  private val increment = halfway && (
    (normalizedSignificand & lowerMask).orR || shiftedRight(0)
  )
  private val roundedRight = shiftedRight +& increment
  private val magnitudeWide = Mux(quantizationShift < 0.S, shiftedLeft, roundedRight)
  private val magnitude = Wire(UInt(8.W))
  magnitude := Mux(magnitudeWide > io.maximumInteger, io.maximumInteger, magnitudeWide)
  private val signedCorrection = Wire(SInt(8.W))
  signedCorrection := Mux(sign, -magnitude.asSInt, magnitude.asSInt)
  io.correction := Mux(zero, 0.S, signedCorrection)

  if (emitCorrectionFloat) {
    val encoder = Module(new Fp32CorrectionToFloat)
    encoder.io.correction := io.correction
    encoder.io.scaleExponent := io.scaleExponent
    io.correctionFloat := encoder.io.result
  } else {
    io.correctionFloat := 0.U
  }
}

/** Exact binary32 encoding of a signed 8-bit correction times a shared
  * power-of-two scale. Kept separate so GTU can register the correction before
  * encoding it for the residual update.
  */
final class Fp32CorrectionToFloat extends Module {
  val io = IO(new Bundle {
    val correction = Input(SInt(8.W))
    val scaleExponent = Input(SInt(10.W))
    val result = Output(UInt(32.W))
  })

  private val sign = io.correction < 0.S
  private val absolute = Mux(
    sign,
    (~io.correction.asUInt + 1.U)(7, 0),
    io.correction.asUInt,
  )
  private val leadingZeros = PriorityEncoder(Reverse(absolute))
  private val highestBit = 7.U - leadingZeros
  private val correctionExponent = io.scaleExponent +& highestBit.zext
  private val normal = correctionExponent >= (-126).S(11.W)
  private val exponentOutput = correctionExponent + 127.S(11.W)
  private val extendedMagnitude = Cat(0.U(16.W), absolute)
  private val normalSignificand = MuxLookup(highestBit, 0.U(24.W))(
    (0 to 7).map(bit => bit.U -> (extendedMagnitude << (23 - bit))(23, 0)),
  )
  private val subnormalShift = io.scaleExponent +& 149.S(10.W)
  private val subnormalLeft = MuxLookup(subnormalShift.asUInt, 0.U(24.W))(
    (0 to 23).map(amount => amount.U -> (extendedMagnitude << amount)(23, 0)),
  )
  private val subnormalRightAmount = (-subnormalShift).asUInt
  private val subnormalRight = MuxLookup(subnormalRightAmount, 0.U(24.W))(
    (0 to 23).map(amount => amount.U -> (extendedMagnitude >> amount)),
  )
  private val subnormalFraction = Mux(
    subnormalShift >= 0.S,
    subnormalLeft(22, 0),
    subnormalRight(22, 0),
  )
  private val encoded = Mux(
    normal,
    Cat(sign, exponentOutput.asUInt(7, 0), normalSignificand(22, 0)),
    Cat(sign, 0.U(8.W), subnormalFraction),
  )
  io.result := Mux(absolute === 0.U, 0.U, encoded)
}
