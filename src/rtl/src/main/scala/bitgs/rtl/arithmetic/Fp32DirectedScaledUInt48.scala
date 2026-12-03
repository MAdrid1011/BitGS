package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, Fill, RegEnable, log2Ceil}

/** Directed binary32 conversion of magnitude * 2^scaleExponent.
  *
  * DPPA products are normalized 24x24 significand products, so every nonzero
  * magnitude has its leading one at bit 46 or 47. roundMagnitudeUp selects a
  * larger representable magnitude whenever discarded bits are nonzero.
  */
final class Fp32DirectedScaledUInt48 extends Module {
  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val magnitude = Input(UInt(48.W))
    val scaleExponent = Input(SInt(12.W))
    val sign = Input(Bool())
    val roundMagnitudeUp = Input(Bool())
    val outputValid = Output(Bool())
    val result = Output(UInt(32.W))
  })

  private class NormalizedStage extends Bundle {
    val zero = Bool()
    val magnitude = UInt(48.W)
    val normalizedMagnitude = UInt(48.W)
    val unbiasedExponent = SInt(13.W)
    val subnormalShift = UInt(6.W)
    val subnormalShiftOverflow = Bool()
    val sign = Bool()
    val roundMagnitudeUp = Bool()
  }

  /** A logarithmic leading-zero tree. Chisel's generic PriorityEncoder lowers
    * this 48-bit search to a serial ternary chain in the generated RTL, which
    * would otherwise dominate the DPPA checker's combinational path.
    */
  private def balancedLeadingZeros(value: UInt): UInt = {
    val width = value.getWidth
    val countBits = log2Ceil(width + 1)

    def search(bits: Seq[Bool], base: Int): (Bool, UInt) = {
      if (bits.length == 1) {
        (bits.head, base.U(countBits.W))
      } else {
        val split = bits.length / 2
        val (upperValid, upperIndex) = search(bits.take(split), base)
        val (lowerValid, lowerIndex) = search(bits.drop(split), base + split)
        val valid = Wire(Bool())
        val index = Wire(UInt(countBits.W))
        valid := upperValid || lowerValid
        index := Mux(upperValid, upperIndex, lowerIndex)
        dontTouch(valid)
        dontTouch(index)
        (valid, index)
      }
    }

    val (valid, count) = search((0 until width).map(offset => value(width - 1 - offset)), 0)
    Mux(valid, count, width.U(countBits.W))
  }

  private val leadingZeros = balancedLeadingZeros(io.magnitude)
  private val leadingBit = 47.S - leadingZeros.zext
  private val unbiasedExponent = io.scaleExponent + leadingBit
  private val normalizedMagnitude = ArithmeticShift.leftTruncate(io.magnitude, leadingZeros)
  private val subnormalShiftSigned = -(io.scaleExponent + 149.S)
  private val boundedSubnormalShift = Mux(
    subnormalShiftSigned > 48.S,
    48.U,
    Mux(subnormalShiftSigned < 0.S, 0.U, subnormalShiftSigned.asUInt),
  )
  private val normalizedStage = RegEnable({
    val next = Wire(new NormalizedStage)
    next.zero := !io.magnitude.orR
    next.magnitude := io.magnitude
    next.normalizedMagnitude := normalizedMagnitude
    next.unbiasedExponent := unbiasedExponent
    next.subnormalShift := boundedSubnormalShift
    next.subnormalShiftOverflow := subnormalShiftSigned > 48.S
    next.sign := io.sign
    next.roundMagnitudeUp := io.roundMagnitudeUp
    next
  }, io.inputValid)
  private val normalizedValid = RegNext(io.inputValid, false.B)

  private val retained = normalizedStage.normalizedMagnitude(47, 24)
  private val normalLost = normalizedStage.normalizedMagnitude(23, 0).orR
  private val roundedNormal = retained +&
    (normalizedStage.roundMagnitudeUp && normalLost)
  private val normalOverflow = roundedNormal(24)
  private val normalExponent =
    normalizedStage.unbiasedExponent + normalOverflow.asUInt.zext + 127.S
  private val normalFraction = Mux(
    normalOverflow,
    0.U(23.W),
    roundedNormal(22, 0),
  )

  private val shiftedSubnormal =
    normalizedStage.magnitude >> normalizedStage.subnormalShift
  private val subnormalLostMask =
    Fill(48, 1.U(1.W)) >> (48.U(6.W) - normalizedStage.subnormalShift)
  private val subnormalLost =
    (normalizedStage.magnitude & subnormalLostMask).orR ||
      normalizedStage.subnormalShiftOverflow
  private val roundedSubnormal = shiftedSubnormal(23, 0) +&
    (normalizedStage.roundMagnitudeUp && subnormalLost)
  private val subnormalToNormal = roundedSubnormal(23)
  private val subnormalEncoding = Mux(
    subnormalToNormal,
    Cat(normalizedStage.sign, 1.U(8.W), 0.U(23.W)),
    Cat(normalizedStage.sign, 0.U(8.W), roundedSubnormal(22, 0)),
  )
  private val overflowEncoding = Mux(
    normalizedStage.roundMagnitudeUp,
    Cat(normalizedStage.sign, "hff".U(8.W), 0.U(23.W)),
    Cat(normalizedStage.sign, "hfe".U(8.W), Fill(23, 1.U(1.W))),
  )
  private val normalEncoding = Mux(
    normalExponent >= 255.S,
    overflowEncoding,
    Cat(normalizedStage.sign, normalExponent.asUInt(7, 0), normalFraction),
  )

  private val encodedResult = Mux(
    normalizedStage.zero,
    0.U,
    Mux(
      normalizedStage.unbiasedExponent < (-126).S,
      subnormalEncoding,
      normalEncoding,
    ),
  )
  io.outputValid := RegNext(normalizedValid, false.B)
  io.result := RegEnable(encodedResult, normalizedValid)
}
