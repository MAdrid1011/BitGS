package bitgs.rtl.cbru

import bitgs.rtl.BitGSParameters
import chisel3._
import chisel3.util.{Decoupled, Mux1H, PopCount, log2Ceil}

/** Distributes the SIMD4 GCU streams over 46 physical DPPA context banks.
  * Eighteen banks receive one additional product row from the segmented GCU
  * multiplier fabric in bit-rendering modes. A reconfigurable logical bank is
  * physically split into two compact rows behind the same external port,
  * avoiding a quadratic 36-slot selection network.
  */
final class CrossChannelProductCompactor(parameters: BitGSParameters) extends Module {
  private val logicalInstances = parameters.cbru.maximumDppaInstances
  private val physicalInstances = parameters.cbru.physicalDppaInstances
  private val inputs = parameters.cbru.contributionLanes
  require(inputs <= physicalInstances)
  require(
    !parameters.mode.bitRendering ||
      inputs <= physicalInstances - parameters.cbru.reconfigurableDppaInstances,
  )
  private val logicalInstanceBits = log2Ceil(logicalInstances)
  private val physicalInstanceBits = log2Ceil(physicalInstances)

  val io = IO(new Bundle {
    val input = Flipped(Vec(inputs, Decoupled(new GaussianContributionResult(parameters))))
    val output = Vec(logicalInstances, Decoupled(new DiagonalProductResult(parameters)))
    val activeInstances = Output(UInt(log2Ceil(logicalInstances + 1).W))
  })

  private val dppas = Seq.tabulate(physicalInstances) { index =>
    Module(new PhysicalDppaBank(
      parameters,
      residentContexts = parameters.cbru.physicalDppaContexts(
        index,
        parameters.mode.bitRendering,
      ),
      productMultipliers = parameters.cbru.physicalPartialProductMultipliers(
        index,
        parameters.mode.bitRendering,
      ),
      roundingCheckerLanes = parameters.cbru.physicalRoundingCheckerLanes(
        index,
        parameters.mode.bitRendering,
      ),
    ))
  }
  private val dppaReady = VecInit(dppas.map(_.io.input.ready))
  private val logicalToPhysical = VecInit(
    (0 until logicalInstances).map { logical =>
      parameters.cbru.logicalToPhysicalDppa(logical).U(physicalInstanceBits.W)
    },
  )
  private val assignmentBase = RegInit(0.U(logicalInstanceBits.W))
  private val logicalAssignment = Wire(Vec(inputs, UInt(logicalInstanceBits.W)))
  private val physicalAssignment = Wire(Vec(inputs, UInt(physicalInstanceBits.W)))
  for (lane <- 0 until inputs) {
    val unwrapped = assignmentBase +& lane.U
    logicalAssignment(lane) := Mux(
      unwrapped >= logicalInstances.U,
      unwrapped - logicalInstances.U,
      unwrapped,
    )
    physicalAssignment(lane) := logicalToPhysical(logicalAssignment(lane))
    io.input(lane).ready := dppaReady(physicalAssignment(lane))
  }

  for ((dppa, index) <- dppas.zipWithIndex) {
    val selected = (0 until inputs).map { lane =>
      io.input(lane).valid && physicalAssignment(lane) === index.U
    }
    assert(PopCount(VecInit(selected)) <= 1.U)
    dppa.io.input.valid := VecInit(selected).asUInt.orR &&
      true.B
    dppa.io.input.bits := Mux1H(selected, io.input.map(_.bits.productTask))
    io.output(index) <> dppa.io.output
  }
  for (index <- physicalInstances until logicalInstances) {
    io.output(index).valid := false.B
    io.output(index).bits := 0.U.asTypeOf(new DiagonalProductResult(parameters))
  }

  private val anyInput = VecInit(io.input.map(_.fire)).asUInt.orR
  when(anyInput) {
    val nextBase = assignmentBase +& inputs.U
    assignmentBase := Mux(
      nextBase >= logicalInstances.U,
      nextBase - logicalInstances.U,
      nextBase,
    )
  }
  private val busyWeights = dppas.zipWithIndex.map { case (dppa, index) =>
    Mux(
      dppa.io.busy,
      parameters.cbru.physicalLogicalCapacity(
        index,
        parameters.mode.bitRendering,
      ).U,
      0.U,
    )
  }
  private val busyGroupCounts = busyWeights.grouped(8).map { group =>
    RegNext(group.reduce(_ +& _), 0.U)
  }.toSeq
  private var busyReduction = busyGroupCounts
  while (busyReduction.length > 1) {
    busyReduction = busyReduction.grouped(2).map {
      case Seq(left, right) => left +& right
      case Seq(single)      => single
    }.toSeq
  }
  io.activeInstances := busyReduction.head
}
