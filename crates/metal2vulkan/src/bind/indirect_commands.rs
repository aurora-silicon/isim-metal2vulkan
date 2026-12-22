//! The indirect-command record format: what a CPU encoder writes into an indirect command
//! buffer's storage, a header and one fixed-size record per command. Under the identity domains a
//! translated function's compute commands (`compute_command`'s pipeline, kernel buffer and
//! threadgroup-memory setters, barriers, concurrent dispatches and reset) write it too, through
//! the buffer's records' device address; its render commands write `pipeline::IndirectDrawLayout`'s
//! records instead, and its other compute operations are refused,
//! `Unsupported{GpuEncodedIndirectCommands, NotImplemented}`.
//!
//! A consumer that writes an indirect command buffer's records on the CPU and reads them back
//! uses it (validation's case model and Metal executor do): [`CommandBuffer::initialize`] writes
//! the header a [`CommandDescriptor`] and an [`Inheritance`] fix and resets every record,
//! [`CommandRecord::encode_into`] writes one command as the CPU's encoder sets it, and
//! [`CommandBuffer::decode`] checks the storage (its sticky encoding fault, the header,
//! every record against the descriptor) before [`CommandBuffer::records`] reads a range back as
//! [`CommandRecord`]s.

pub use crate::indirect_commands::{
    Action, Bindings, BufferBinding, BufferStage, CommandBuffer, CommandBufferError,
    CommandDescriptor, CommandRecord, ComputeDispatch, Inheritance, RecordError, RecordView,
    RenderDraws, StateSource, BINDING_COUNT, COMMAND_BUFFER_HEADER_BYTES, COMMAND_BYTES,
    THREADGROUP_BUFFER_ARGUMENT_COUNT,
};
