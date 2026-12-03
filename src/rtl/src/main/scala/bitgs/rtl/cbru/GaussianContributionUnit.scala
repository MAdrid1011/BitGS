package bitgs.rtl.cbru

import bitgs.rtl.BitGSParameters
import bitgs.rtl.arithmetic.{Fp32FmaPipeline, Fp32PipelineLatency}
import chisel3._
import chisel3.util.{Cat, Decoupled, Queue, ShiftRegister, log2Ceil}

/** Pipelined alpha/visibility update with one shared exact product. */
final class GaussianContributionUnit(parameters: BitGSParameters) extends Module {
  val io = IO(new Bundle {
    val input = Flipped(Decoupled(new GaussianContributionTask(parameters)))
    val output = Decoupled(new GaussianContributionResult(parameters))
  })

  private val outputQueueEntries = Fp32PipelineLatency.Fma + 1
  private val outputQueue = Module(
    new Queue(new GaussianContributionResult(parameters), outputQueueEntries),
  )
  io.output <> outputQueue.io.deq

  private val outstanding = RegInit(0.U(log2Ceil(outputQueueEntries + 1).W))
  io.input.ready := outstanding < outputQueueEntries.U || io.output.fire
  when(io.input.fire =/= io.output.fire) {
    outstanding := Mux(io.input.fire, outstanding + 1.U, outstanding - 1.U)
  }

  private val nextTransmittance = Module(new Fp32FmaPipeline)
  nextTransmittance.io.inputValid := io.input.fire
  nextTransmittance.io.accumulator := io.input.bits.state.transmittance
  nextTransmittance.io.left := io.input.bits.state.transmittance
  nextTransmittance.io.right := Cat(~io.input.bits.alpha(31), io.input.bits.alpha(30, 0))

  private val delayedTask = ShiftRegister(
    io.input.bits,
    Fp32PipelineLatency.Fma,
  )
  outputQueue.io.enq.valid := nextTransmittance.io.outputValid
  outputQueue.io.enq.bits.buffer := delayedTask.buffer
  outputQueue.io.enq.bits.productTask.buffer := delayedTask.buffer
  outputQueue.io.enq.bits.productTask.contextId := delayedTask.contextId
  outputQueue.io.enq.bits.productTask.pixelIndex := delayedTask.pixelIndex
  outputQueue.io.enq.bits.productTask.accumulator := delayedTask.state.color
  outputQueue.io.enq.bits.productTask.visibility := Cat(
    ~nextTransmittance.io.productResult(31),
    nextTransmittance.io.productResult(30, 0),
  )
  outputQueue.io.enq.bits.productTask.color := delayedTask.color
  outputQueue.io.enq.bits.productTask.nextTransmittance := nextTransmittance.io.result
  outputQueue.io.enq.bits.nextTransmittance := nextTransmittance.io.result
  when(nextTransmittance.io.outputValid) {
    assert(outputQueue.io.enq.ready)
  }
}
