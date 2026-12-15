// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
use super::with_input_writes;
use ash::vk::{self, Handle};
use metal2vulkan::pipeline::IN_PLACE_COLORS;

#[test]
fn input_updates_keep_sparse_bindings_and_live_image_infos() {
    let set = vk::DescriptorSet::from_raw(71);
    // Every subset includes the empty, full, first-only and last-only updates. The view
    // values distinguish slots and catch a packed array being used as binding numbers.
    for mask in 0..1u32 << IN_PLACE_COLORS {
        let layout_for = |color: u32| {
            if color % 2 == 0 {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
            }
        };
        let views = (0..IN_PLACE_COLORS)
            .filter(|color| mask & (1 << color) != 0)
            .map(|color| {
                (
                    color,
                    vk::ImageView::from_raw(100 + u64::from(color)),
                    layout_for(color),
                )
            });
        let mut calls = 0;
        with_input_writes(set, views, |writes| {
            calls += 1;
            assert_eq!(writes.len(), mask.count_ones() as usize);
            let mut found = 0;
            for write in writes {
                assert_eq!(write.dst_set, set);
                assert_eq!(write.dst_array_element, 0);
                assert_eq!(write.descriptor_count, 1);
                assert_eq!(
                    write.descriptor_type.as_raw(),
                    vk::DescriptorType::INPUT_ATTACHMENT.as_raw()
                );
                assert!(write.p_next.is_null());
                let color = write.dst_binding;
                assert!(color < IN_PLACE_COLORS);
                assert_eq!(found & (1 << color), 0);
                found |= 1 << color;
                // SAFETY: with_input_writes keeps one initialized image info per write alive
                // until this callback returns, as vkUpdateDescriptorSets requires.
                let info = unsafe { &*write.p_image_info };
                assert_eq!(info.image_view.as_raw(), 100 + u64::from(color));
                assert_eq!(
                    info.image_layout.as_raw(),
                    layout_for(color).as_raw()
                );
                assert_eq!(info.sampler, vk::Sampler::null());
            }
            assert_eq!(found, mask);
            assert!(writes
                .windows(2)
                .all(|pair| pair[0].dst_binding < pair[1].dst_binding));
        });
        assert_eq!(calls, 1);
    }
}
