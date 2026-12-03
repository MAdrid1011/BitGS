package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, MuxLookup}

/** Exact binary32 division by a positive power of two with nearest-even
  * rounding only when the result crosses into the subnormal range.
  */
final class Fp32ScaleDownPowerOfTwo(shift: Int) extends Module {
  require(shift > 0 && shift < 24)

  val io = IO(new Bundle {
    val input = Input(UInt(32.W))
    val output = Output(UInt(32.W))
  })

  private val sign = io.input(31)
  private val exponent = io.input(30, 23)
  private val fraction = io.input(22, 0)
  private val special = exponent.andR
  private val normalResult = Cat(sign, exponent - shift.U, fraction)
  private val significand = Cat(exponent =/= 0.U, fraction)
  private val subnormalShift = Mux(
    exponent === 0.U,
    shift.U,
    shift.U - exponent + 1.U,
  )
  private val shifted = significand >> subnormalShift
  private val halfway = MuxLookup(subnormalShift, false.B)(
    (1 to 23).map(amount => amount.U -> significand(amount - 1)),
  )
  private val lowerMask = MuxLookup(subnormalShift, 0.U(24.W))(
    (0 to 23).map { amount =>
      amount.U -> (
        if (amount <= 1) 0.U(24.W)
        else ((BigInt(1) << (amount - 1)) - 1).U(24.W)
      )
    },
  )
  private val increment = halfway && ((significand & lowerMask).orR || shifted(0))
  private val rounded = shifted +& increment
  private val roundedToNormal = rounded(23)
  private val subnormalResult = Mux(
    roundedToNormal,
    Cat(sign, 1.U(8.W), 0.U(23.W)),
    Cat(sign, 0.U(8.W), rounded(22, 0)),
  )

  io.output := Mux(
    special,
    io.input,
    Mux(exponent > shift.U, normalResult, subnormalResult),
  )
}
