package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, MuxLookup}

object Fp32Convert {
  /** Convert finite binary32 to signed floor with saturation at Int32 bounds. */
  def floorToSInt(value: UInt): SInt = {
    val sign = value(31)
    val exponent = value(30, 23)
    val fraction = value(22, 0)
    val significand = Cat(exponent =/= 0.U, fraction)
    val unbiasedExponent = exponent.zext - 127.S
    val overflow = exponent.andR || unbiasedExponent >= 31.S
    val belowOne = unbiasedExponent < 0.S
    val leftShift = Mux(
      unbiasedExponent > 23.S,
      (unbiasedExponent - 23.S).asUInt,
      0.U,
    )
    val rightShift = Mux(
      unbiasedExponent < 23.S && unbiasedExponent >= 0.S,
      (23.S - unbiasedExponent).asUInt,
      0.U,
    )
    val shiftedLeft = MuxLookup(leftShift, Cat(0.U(8.W), significand))(
      (0 to 7).map(amount =>
        amount.U -> (Cat(0.U(8.W), significand) << amount)(31, 0)
      ),
    )
    val shiftedRight = significand >> rightShift
    val magnitude = Mux(
      belowOne,
      0.U(32.W),
      Mux(unbiasedExponent >= 23.S, shiftedLeft, shiftedRight),
    )
    val fractionalMask = MuxLookup(rightShift, 0.U(24.W))(
      (0 to 23).map { shift =>
        shift.U -> (if (shift == 0) 0.U(24.W) else ((BigInt(1) << shift) - 1).U(24.W))
      },
    )
    val hasFraction = Mux(
      belowOne,
      exponent.orR || fraction.orR,
      rightShift =/= 0.U && (significand & fractionalMask).orR,
    )
    val negative = -magnitude.asSInt - hasFraction.asUInt.zext
    val finite = Mux(sign, negative, magnitude.asSInt)
    Mux(
      overflow,
      Mux(sign, "h80000000".U.asSInt, "h7fffffff".U.asSInt),
      finite,
    )
  }
}

final class Fp32FloorToSInt extends Module {
  val io = IO(new Bundle {
    val value = Input(UInt(32.W))
    val result = Output(SInt(32.W))
  })

  io.result := Fp32Convert.floorToSInt(io.value)
}
