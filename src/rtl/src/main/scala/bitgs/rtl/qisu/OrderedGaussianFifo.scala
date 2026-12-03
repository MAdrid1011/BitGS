package bitgs.rtl.qisu

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.{Decoupled, Queue, log2Ceil}

final class OrderedGaussianFifo(parameters: BitGSParameters) extends Module {
  val io = IO(new Bundle {
    val input = Flipped(Decoupled(new OrderedGaussianRecord(parameters)))
    val output = Decoupled(new OrderedGaussianRecord(parameters))
    val occupancy = Output(UInt(log2Ceil(parameters.qisu.orderedFifoEntries + 1).W))
    val empty = Output(Bool())
  })

  private val queue = Module(new Queue(
    new OrderedGaussianRecord(parameters),
    parameters.qisu.orderedFifoEntries,
  ))
  queue.io.enq <> io.input
  io.output <> queue.io.deq
  io.occupancy := queue.io.count
  io.empty := queue.io.count === 0.U
}
