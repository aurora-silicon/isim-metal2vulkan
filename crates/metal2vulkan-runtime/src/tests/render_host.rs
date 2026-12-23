//! A draw whose writes the host may read, and the barrier that ends its segment: the stores of a
//! native pipeline's functions are known by its recipe alone (`Draws::native_writes`), since no
//! binding of such a pipeline says that it writes.

use super::{writes_host, Declarations, Tables, TABLES};
use crate::record::end_barrier;
use crate::tests::indirect::draws;
use ash::vk;

#[test]
fn a_native_functions_stores_reach_the_host() {
    let tables: [Tables; TABLES] = std::array::from_fn(|_| Tables::new());
    let mut content = draws(Vec::new());
    let mut declared = Declarations::default();
    let reaches = |host: bool| {
        let barrier = end_barrier(host);
        assert!(barrier
            .src_stage_mask
            .contains(vk::PipelineStageFlags2::ALL_COMMANDS));
        assert!(barrier
            .src_access_mask
            .contains(vk::AccessFlags2::MEMORY_WRITE));
        (
            barrier
                .dst_stage_mask
                .contains(vk::PipelineStageFlags2::HOST),
            barrier
                .dst_access_mask
                .contains(vk::AccessFlags2::HOST_READ),
        )
    };
    assert_eq!(
        reaches(writes_host(&content, &tables, &declared)),
        (false, false)
    );
    content.native_writes = true;
    assert_eq!(
        reaches(writes_host(&content, &tables, &declared)),
        (true, true)
    );
    // The others need no buffer bound either.
    content.native_writes = false;
    content.writes_unbound = true;
    assert_eq!(
        reaches(writes_host(&content, &tables, &declared)),
        (true, true)
    );
    content.writes_unbound = false;
    declared.host_write = true;
    assert_eq!(
        reaches(writes_host(&content, &tables, &declared)),
        (true, true)
    );
}
