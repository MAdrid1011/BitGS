package bitgs.rtl.ppu

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.{Decoupled, log2Ceil}

/** Thirty-two-task compact queue with sixteen-task enqueue and dequeue ports.
  *
  * Tasks remain compact in a circular register file. The wide ports match one
  * PPU lane group, so partially filled producer batches are combined without
  * reserving an entire sixteen-entry slot.
  */
final class ProjectionTaskQueue(
  parameters: BitGSParameters,
) extends Module {
  private val depth = parameters.ppu.readyQueueEntries
  private val lanes = parameters.ppu.lanes
  private val pointerBits = log2Ceil(depth)
  private val countBits = log2Ceil(depth + 1)
  private val layerBits = log2Ceil(
    depth * parameters.ppu.refinementLayers + 1,
  )

  val io = IO(new Bundle {
    val input = Flipped(Decoupled(new ProjectionBatch(parameters)))
    val output = Decoupled(new ProjectionBatch(parameters))
    val occupancy = Output(UInt(countBits.W))
    val layerWork = Output(UInt(layerBits.W))
  })

  private val storage = Reg(Vec(depth, new ProjectionTask(parameters)))
  private val storedKind = Reg(UInt(ProjectionWorkKind.bits.W))
  private val head = RegInit(0.U(pointerBits.W))
  private val occupancy = RegInit(0.U(countBits.W))
  private val layerWork = RegInit(0.U(layerBits.W))
  private val outputCount = Mux(occupancy > lanes.U, lanes.U, occupancy)
  private val popCount = Mux(io.output.fire, outputCount, 0.U)

  // Admission uses only registered occupancy.  Crediting a concurrent dequeue
  // here creates a ready path through the PPU scheduler and back into every
  // storage write decoder.  The one-batch reserve keeps enqueue and dequeue
  // fully pipelined while making the compact queue a clean timing boundary.
  io.input.ready := occupancy + io.input.bits.count <= depth.U
  io.output.valid := occupancy =/= 0.U
  io.output.bits.kind := storedKind
  io.output.bits.count := outputCount
  io.occupancy := occupancy
  io.layerWork := layerWork

  for (lane <- 0 until lanes) {
    val readIndex = (head + lane.U)(pointerBits - 1, 0)
    io.output.bits.tasks(lane) := storage(readIndex)
  }

  private val tail = (head + occupancy)(pointerBits - 1, 0)
  for (lane <- 0 until lanes) {
    val writeIndex = (tail + lane.U)(pointerBits - 1, 0)
    when(io.input.fire && lane.U < io.input.bits.count) {
      storage(writeIndex) := io.input.bits.tasks(lane)
    }
  }

  private val inputLayerWork = (0 until lanes).map { lane =>
    Mux(
      io.input.fire && lane.U < io.input.bits.count,
      io.input.bits.tasks(lane).remainingLayers,
      0.U,
    )
  }.reduce(_ +& _)
  private val outputLayerWork = (0 until lanes).map { lane =>
    Mux(
      io.output.fire && lane.U < outputCount,
      io.output.bits.tasks(lane).remainingLayers,
      0.U,
    )
  }.reduce(_ +& _)

  when(io.input.fire) {
    when(occupancy =/= 0.U) {
      assert(io.input.bits.kind === storedKind)
    }
    storedKind := io.input.bits.kind
    assert(io.input.bits.count =/= 0.U)
    assert(io.input.bits.count <= lanes.U)
  }

  when(io.input.fire || io.output.fire) {
    occupancy := occupancy + Mux(io.input.fire, io.input.bits.count, 0.U) - popCount
    layerWork := layerWork + inputLayerWork - outputLayerWork
  }
  when(io.output.fire) {
    head := (head + outputCount)(pointerBits - 1, 0)
  }
}
