//! Format the main execution only. The separate mid-checkpoint crash witness
//! in the same test runs on a cloned device and is a different execution.
use ethrexdb::BlockId;
use ethrexdb_soundness::m58_trace::ProjectedM58State;
use std::collections::BTreeMap;

pub fn export(trace: &[(&str, ProjectedM58State)]) {
    // Init in M58 already has an attached directory. Start just after
    // building it on the real, empty database.
    assert_eq!(trace.len(), 25);
    assert_eq!(trace.last().unwrap().0, "Recover");
    let Some(path) = std::env::var_os("ETHREXDB_TLC_OBSERVATIONS") else {
        return;
    };
    // Preserve equality of the complete (height, hash, state root) identity,
    // including the two competing blocks at height three.
    let mut forks = BTreeMap::<u64, Vec<BlockId>>::new();
    let mut identity = |block: BlockId| {
        let seen = forks.entry(block.number).or_default();
        if !seen.contains(&block) {
            seen.push(block);
        }
        let index = seen.iter().position(|b| b == &block).unwrap();
        let fork = index + usize::from(block.number != 0);
        assert!(fork <= 2);
        format!("[num |-> {}, fork |-> {fork}]", block.number)
    };
    let boolean = |b| if b { "TRUE" } else { "FALSE" };
    let mut rows = Vec::new();
    for (action, s) in trace {
        let durable = identity(s.durable);
        let chain = s
            .ring_chain
            .iter()
            .map(|&(parent, block)| format!("<<{},{}>>", identity(parent), identity(block)))
            .collect::<Vec<_>>()
            .join(",");
        rows.push(format!(
            r#"<<"{action}", <<{},{durable},<<{chain}>>,{},{},{},{},{},{},{}>>>>"#,
            s.disk_gen,
            s.rollback_floor,
            s.ckpt_in_flight,
            boolean(s.lidx_attached),
            s.lidx_snap_gen,
            s.lidx_bound_gen,
            s.active_readers,
            boolean(s.crashed)
        ));
    }
    let module = format!(
        "---- MODULE LiveData ----\nObserved == <<\n{}\n>>\n====\n",
        rows.join(",\n")
    );
    std::fs::write(path, module).unwrap();
}
