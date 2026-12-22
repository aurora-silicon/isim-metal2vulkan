//! The encoder's side of the native lane ([`crate::lane`]): arming it after an ordinary draw,
//! its draws, and recording its words before anything else records.
use super::*;

/// The native lane (`crate::lane`).
impl RenderCommandEncoder {
    /// After an ordinary draw of `pipeline` with `primitives` that needed nothing a draw looks at
    /// each time: arms the lane where the pipeline is native, drawn through itself, and the pass
    /// holds nothing a draw of it looks at again. `index` is the draw's index buffer, its address
    /// ([`Handle::address`]) and its binding, which the draw bound.
    pub(super) fn lane_arm(
        &mut self,
        pipeline: vk::Pipeline,
        primitives: (vk::PrimitiveTopology, bool),
        index: Option<(usize, (vk::Buffer, u64, vk::IndexType))>,
    ) {
        let native = (self.pipeline.as_ref()).is_some_and(|state| state.inner.compiled.is_native());
        let plain = native
            && crate::lane::entry().is_some()
            && self.words == 0
            && self.srgb == [0; 2]
            && !self.chroma.any()
            && !self.folded
            && self.shadowed.is_empty()
            && self.moved.is_empty()
            && !self.facts.levels
            && !self.facts.host
            && !self.results.counting()
            && !self.core.heap_ids.any_linked();
        if !plain {
            self.lane.disarm();
            return;
        }
        let lane = &mut self.lane;
        lane.armed = true;
        lane.pipeline = pipeline;
        lane.topology = Some(primitives);
        lane.raster = Some(self.raster);
        lane.dirty = 0;
        lane.index = index.map(|(_, bound)| bound);
        lane.kept_index = index.map_or(0, |(address, _)| address);
    }

    /// A draw through the native lane: `Ok(false)` where it needs the ordinary path, which then
    /// records it after the lane's words and refuses what it refuses. Changes nothing before it
    /// knows it takes the draw but the vertex buffers and push bytes it records, which the
    /// ordinary path finds recorded.
    pub(super) fn lane_draw(
        &mut self,
        (topology, restart): (vk::PrimitiveTopology, bool),
        call: Call<'_>,
        instances: Option<[u32; 2]>,
    ) -> Result<bool, Error> {
        let Some([instance_count, base_instance]) = instances else {
            return Ok(false);
        };
        let (count, indices, base_vertex, first) = match call {
            Call::Direct {
                vertex_start,
                vertex_count,
            } => (vertex_count, None, 0, vertex_start),
            Call::Indexed {
                index_count,
                indices,
                base_vertex,
            } => (index_count, Some(indices), base_vertex, 0),
            _ => return Ok(false),
        };
        // What the ordinary path refuses, counts nothing for, or records more for.
        if count == 0
            || instance_count == 0
            || self.lane.topology != Some((topology, restart))
            || self.lane.raster != Some(self.raster)
            || self.refused.is_some()
            || self.memoryless
            || (self.tests.stencil && self.pass.stencil.is_none())
            || !self.shadowed.is_empty()
            || !self.moved.is_empty()
            || self.results.counting()
            || self.core.heap_ids.any_linked()
        {
            return Ok(false);
        }
        let Some(state) = &self.pipeline else {
            return Ok(false);
        };
        let compiled = &state.inner.compiled;
        let draws = &compiled.draws;
        let lines = matches!(
            topology,
            vk::PrimitiveTopology::LINE_LIST | vk::PrimitiveTopology::LINE_STRIP
        );
        if (draws.first_instance_zero && base_instance != 0) || (lines && self.line_width != 1.0) {
            return Ok(false);
        }
        let building = (self.building.as_deref())
            .expect("an encoder holds its command buffer's recording until it ends");
        if !building.graphics_bound(self.lane.pipeline) {
            return Ok(false);
        }
        // Copies a texture over a buffer owes before the draw reads.
        let overs = building.copies_over()
            && (self.tables.iter().any(|tables| tables.copied > 0)
                || self.declared.copied > 0
                || building.overs_ahead());
        if overs {
            return Ok(false);
        }
        // The index buffer, as the ordinary path checks it.
        let index = match indices {
            None => None,
            Some(IndexBuffer {
                buffer,
                offset,
                index_type,
            }) => {
                if !buffer.is_of(&self.core) || buffer.managed_overs().is_some() {
                    return Ok(false);
                }
                let size = match index_type {
                    IndexType::UInt16 => 2,
                    IndexType::UInt32 => 4,
                };
                let end = u64::from(count)
                    .checked_mul(size)
                    .and_then(|bytes| offset.checked_add(bytes));
                if offset % size != 0 || end.is_none_or(|end| end > buffer.length()) {
                    return Ok(false);
                }
                let (reached, at) = buffer.device_range();
                let place = at + offset;
                if !place.is_multiple_of(size) {
                    return Ok(false);
                }
                let ty = metal2vulkan::metal::state::index_type(index_type);
                Some((
                    buffer,
                    (reached, place, vk::IndexType::from_raw(ty.as_raw())),
                ))
            }
        };
        // The vertex buffers, as `Facts::find` finds them, where a binding or offset changed: a
        // Managed buffer's draw copies first, which the ordinary path records.
        const MAX: usize = 8;
        let vertex = self.lane.dirty & crate::lane::VB != 0 || self.dirty_offsets != [0; TABLES];
        let mut bound = [(0, vk::Buffer::null(), 0); MAX];
        let bindings = draws.bindings.len();
        if vertex {
            if bindings > MAX {
                return Ok(false);
            }
            for (at, &input) in bound.iter_mut().zip(&draws.bindings) {
                if matches!(
                    input.stride,
                    BindingStride::PerBind { .. } | BindingStride::NativePerBind
                ) {
                    return Ok(false);
                }
                let (buffer, offset) =
                    match self.tables[input.table()].buffers.get(input.index as usize) {
                        Some(Bound::Buffer { buffer, offset, .. }) => {
                            if buffer.held().1.is_some() {
                                return Ok(false);
                            }
                            match vertex_range(input.index, buffer, *offset) {
                                Ok(range) => range,
                                Err(_) => return Ok(false),
                            }
                        }
                        Some(Bound::Bytes(placed, ..)) => (placed.buffer, placed.offset),
                        Some(Bound::Empty) | None => return Ok(false),
                    };
                *at = (input.binding, buffer, offset);
            }
        }
        // The textures, as `Facts::find` and `bind_content` look at a native pipeline's: of the
        // usage its reads ask, no attachment of the pass, and none a content of the state reads.
        let resources = self.lane.dirty & crate::lane::RESOURCES != 0;
        if resources {
            for &(table, slot, asked) in &draws.usages {
                if let Some(texture) = self.tables[table].texture(slot) {
                    let stage = match table {
                        VERTEX => Stage::Vertex,
                        _ => Stage::Fragment,
                    };
                    if check_usage(stage, slot, asked, texture.metal_usage()).is_err() {
                        return Ok(false);
                    }
                }
            }
            for &(table, slot, access) in &draws.textures {
                let Some(texture) = self.tables[table].texture(slot) else {
                    continue;
                };
                let hazard = texture.hazard_id();
                if access != Access::Read
                    || texture.chroma_pairs()
                    || texture.two_plane()
                    || self.pass.targets().any(|t| t.texture.hazard_id() == hazard)
                {
                    return Ok(false);
                }
            }
        }
        // The draw is the lane's: its dynamic state first, recorded as the ordinary path records it.
        if self.dirty != 0 {
            // SAFETY: the lane is armed inside the pass's rendering, which nothing ended since.
            unsafe { self.record_state(Some((topology, restart)), false) };
        }
        let building = (self.building.as_deref_mut())
            .expect("an encoder holds its command buffer's recording until it ends");
        if vertex {
            for &(binding, buffer, offset) in &bound[..bindings] {
                if building.vertex_needed(binding, buffer, offset, None) {
                    self.lane.vertex_buffer(binding, buffer, offset);
                }
            }
        }
        if resources {
            let Some(state) = &self.pipeline else {
                return Ok(false);
            };
            let factors = (self.factors.as_ref()).map_or(0, |(buffer, offset)| {
                buffer.gpu_address().wrapping_add(*offset)
            });
            let [patches, control_points] = self.patch_indices;
            let Viewport {
                znear: near,
                zfar: far,
                ..
            } = self.viewports[0];
            fill_push(
                (&mut self.push, &mut self.blocks),
                (
                    &self.tables,
                    self.facts.nil,
                    [factors, patches, control_points],
                ),
                [
                    self.alpha_test,
                    self.viewport_count as u32,
                    (near as f32).to_bits(),
                    ((far - near) as f32).to_bits(),
                ],
                (&self.moved, &self.shadow_slots, &self.in_place, &self.pass),
                state,
            );
            if let Some((offset, bytes)) = building.push_changed(&self.push) {
                self.lane.push(offset, bytes);
            }
        }
        match index {
            Some((buffer, binding)) => {
                let address = Handle::address(buffer);
                if self.lane.kept_index != address {
                    building.keep(buffer);
                    self.lane.kept_index = address;
                }
                if self.lane.index != Some(binding) {
                    let (reached, place, ty) = binding;
                    self.lane.index_buffer(reached, place, ty);
                    self.lane.index = Some(binding);
                }
                (self.lane).draw_indexed(count, instance_count, base_vertex, base_instance);
            }
            None => self
                .lane
                .draw([count, instance_count, first, base_instance]),
        }
        self.written_again();
        (self.drew, self.pass_drew) = (true, true);
        self.dirty_offsets = [0; TABLES];
        self.lane.dirty = 0;
        // An ordinary draw after the lane's finds its facts and fills its push bytes again.
        self.facts.held = false;
        self.push_filled = false;
        if self.lane.full() {
            self.lane_flush();
        }
        Ok(true)
    }

    /// Records the lane's pending words into the encoder's command buffer: before anything else
    /// records into it. A stream the driver refuses fails the command buffer, as plain Metal
    /// fails one whose command it cannot run.
    pub(super) fn lane_flush(&mut self) {
        if self.lane.words.is_empty() {
            return;
        }
        // SAFETY: the lane's words follow an armed draw inside the pass's rendering, with set 1
        // and the lane's pipeline bound, and the command buffer keeps every object they name
        // (the encoder's tables lend them, and the lane keeps its index buffers).
        if let Err(result) = unsafe { self.lane.flush(self.command) } {
            eprintln!("metal2vulkan: the native lane's draws were refused ({result:?})");
            self.lane.disarm();
            if let Some(building) = self.building.as_deref_mut() {
                building.invalid_resource();
            }
        }
    }

    /// A call the lane does not follow: its pending words recorded, and the lane disarmed.
    pub(super) fn lane_off(&mut self) {
        self.lane_flush();
        self.lane.disarm();
    }
}
