package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.log2Ceil

/** Logarithmic barrel-shift helpers with explicit stage boundaries in emitted
  * RTL. The boundaries are combinational wires, not extra cycles.
  */
private[rtl] object ArithmeticShift {
  def leadingZeros(value: UInt): UInt = {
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
    Mux(valid, count, 0.U(countBits.W))
  }

  def leftTruncate(value: UInt, shift: UInt): UInt = {
    val width = value.getWidth
    var stage = value
    for (bit <- 0 until shift.getWidth) {
      val amount = 1 << bit
      val shifted = (stage << amount)(width - 1, 0)
      val next = Wire(UInt(width.W))
      next := Mux(shift(bit), shifted, stage)
      dontTouch(next)
      stage = next
    }
    stage
  }
}
