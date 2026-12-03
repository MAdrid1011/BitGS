package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.{Cat, MuxLookup, PriorityEncoder, Reverse, isPow2, log2Ceil}

/** Minimum shared power-of-two scale exponent for a nonnegative FP32 radius. */
final class Fp32SharedExponent(maximumInteger: Int) extends Module {
  require(maximumInteger > 0 && maximumInteger < 128)
  require(isPow2(maximumInteger + 1))
  private val integerPower = log2Ceil(maximumInteger + 1) - 1

  val io = IO(new Bundle {
    val radius = Input(UInt(32.W))
    val scaleExponent = Output(SInt(10.W))
  })

  private val exponent = io.radius(30, 23)
  private val fraction = io.radius(22, 0)
  private val significand = Cat(exponent =/= 0.U, fraction)
  private val zero = !exponent.orR && !fraction.orR
  private val leadingZeros = PriorityEncoder(Reverse(significand))
  private val unbiased = Mux(
    exponent === 0.U,
    (-126).S(10.W) - leadingZeros.zext,
    exponent.zext - 127.S(10.W),
  )
  private val base = unbiased - integerPower.S(10.W)

  // maximumInteger is 2^n-1. After normalization, exceeding its exact
  // threshold requires the n-1 fraction-prefix bits to all be one and at
  // least one lower bit to be one. Expressing that predicate directly avoids
  // the 24-bit variable shifter formerly used only for this comparison.
  private val normalThresholdExceeded =
    fraction(22, 23 - integerPower).andR &&
      fraction(22 - integerPower, 0).orR
  private val subnormalThresholdExceeded = MuxLookup(leadingZeros, false.B)(
    (1 to 23).map { amount =>
      val highestBit = 23 - amount
      amount.U -> (
        if (highestBit > integerPower) {
          fraction(highestBit - 1, highestBit - integerPower).andR &&
            fraction(highestBit - integerPower - 1, 0).orR
        } else {
          false.B
        }
      )
    },
  )
  private val thresholdExceeded = Mux(
    exponent.orR,
    normalThresholdExceeded,
    subnormalThresholdExceeded,
  )
  io.scaleExponent := Mux(
    zero,
    0.S,
    base + thresholdExceeded.asUInt.zext,
  )
}
