package bitgs.rtl.arithmetic

/** Fixed operator latencies used to keep data and transaction tags aligned. */
object Fp32PipelineLatency {
  val Add: Int = 3
  val Multiply: Int = 6
  val Fma: Int = 7
  val DirectedScaledUInt48: Int = 2
  val ScaledUInt48Add: Int = 4
  val PositiveInterval: Int = 4
}
