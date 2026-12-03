package bitgs.rtl.arithmetic

import chisel3._
import chisel3.util.Cat

/** Total-order helpers for finite IEEE-754 binary32 values.
  *
  * Flipping the sign bit for positive values and complementing negative values
  * maps binary32 encodings to monotonically ordered unsigned keys. Signed zero
  * is normalized so interval comparisons do not distinguish +0 from -0.
  */
object Fp32Order {
  private def isZero(value: UInt): Bool = !value(30, 0).orR

  def key(value: UInt): UInt = {
    val normalized = Mux(isZero(value), 0.U(32.W), value)
    Mux(
      normalized(31),
      ~normalized,
      Cat(~normalized(31), normalized(30, 0)),
    )
  }

  def lessThan(left: UInt, right: UInt): Bool = key(left) < key(right)
  def lessThanOrEqual(left: UInt, right: UInt): Bool = key(left) <= key(right)
  def greaterThan(left: UInt, right: UInt): Bool = key(left) > key(right)
  def maximum(left: UInt, right: UInt): UInt = Mux(greaterThan(left, right), left, right)
  def minimum(left: UInt, right: UInt): UInt = Mux(lessThan(left, right), left, right)
}
