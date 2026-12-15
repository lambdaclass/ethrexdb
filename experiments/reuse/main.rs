//! Shadow-only evaluation of one fixed read-only Prague contract.
//! Run ordinary LEVM for every case. No cached result can be committed.
#![forbid(unsafe_code)]

use ethrex_common::{
    Address, Bytes, H256, U256,
    types::{
        AccountState, ChainConfig, Code, CodeMetadata, EIP1559Transaction, Fork, Transaction,
        TxKind,
    },
};
use ethrex_crypto::NativeCrypto;
use ethrex_levm::{
    Environment,
    db::{Database, gen_db::GeneralizedDatabase},
    errors::{DatabaseError, ExecutionReport, TxResult, VMError},
    tracing::LevmCallTracer,
    vm::{VM, VMType},
};
use ethrexdb::{
    At, BlockId, BranchLimits, Config, EthrexStateView, FaultInjectingMemoryStore, FlatBlockUpdate,
    U256 as Word, hash_address, hash_slot, keccak256,
};
use std::sync::Arc;

const CONTRACT: [u8; 20] = [0x42; 20];
const ROUNDS: usize = 16;
const GAS_LIMIT: u64 = 100_000;

fn bytecode() -> Bytes {
    // Require slot[0] != 0. Return H*(slot[slot[1]]) XOR H*(slot[2]).
    let mut code = vec![0x60, 0, 0x54, 0x60, 9, 0x57, 0x5f, 0x5f, 0xfd, 0x5b];
    for key in [1, 2] {
        code.extend([0x60, key, 0x54]);
        if key == 1 {
            code.push(0x54);
        }
        for _ in 0..ROUNDS {
            code.extend([0x5f, 0x52, 0x60, 32, 0x5f, 0x20]);
        }
    }
    code.extend([0x18, 0x5f, 0x52, 0x60, 32, 0x5f, 0xf3]);
    code.into()
}

struct Oracle {
    code: Code,
    state: Arc<EthrexStateView>,
}

impl Database for Oracle {
    fn get_account_state(&self, address: Address) -> Result<AccountState, DatabaseError> {
        let mut account = AccountState::default();
        if address == Address::from(CONTRACT) {
            account.nonce = 1;
            account.code_hash = self.code.hash;
        } else if address == Address::from_low_u64_be(0x1001) {
            account.balance = U256::from(1_000_000_000u64);
        }
        Ok(account)
    }

    fn get_storage_value(&self, address: Address, key: H256) -> Result<U256, DatabaseError> {
        let value = self
            .state
            .storage_at(&address.0, &ethrexdb::H256(key.0))
            .map_err(|e| DatabaseError::Custom(e.to_string()))?
            .unwrap_or_default();
        Ok(U256::from_big_endian(&value.0))
    }

    fn get_account_code(&self, hash: H256) -> Result<Code, DatabaseError> {
        Ok(if hash == self.code.hash {
            self.code.clone()
        } else {
            Code::default()
        })
    }
    fn get_code_metadata(&self, hash: H256) -> Result<CodeMetadata, DatabaseError> {
        Ok(CodeMetadata {
            length: self.get_account_code(hash)?.len() as u64,
        })
    }
    fn get_chain_config(&self) -> Result<ChainConfig, DatabaseError> {
        Ok(ChainConfig::default())
    }
    fn get_block_hash(&self, _: u64) -> Result<H256, DatabaseError> {
        Ok(H256::zero())
    }
}

fn execute(state: Arc<EthrexStateView>) -> ExecutionReport {
    let code = Code::from_bytecode(bytecode(), &NativeCrypto);
    let mut db = GeneralizedDatabase::new(Arc::new(Oracle { code, state }));
    let tx = Transaction::EIP1559Transaction(EIP1559Transaction {
        chain_id: 1,
        gas_limit: GAS_LIMIT,
        to: TxKind::Call(Address::from(CONTRACT)),
        max_fee_per_gas: 1,
        ..Default::default()
    });
    let mut env = Environment {
        origin: Address::from_low_u64_be(0x1001),
        gas_limit: GAS_LIMIT,
        block_gas_limit: 30_000_000,
        block_number: 22_000_123,
        chain_id: U256::one(),
        tx_max_fee_per_gas: Some(U256::one()),
        ..Default::default()
    };
    env.config.fork = Fork::Prague;
    let mut vm = VM::new(
        env,
        &mut db,
        &tx,
        LevmCallTracer::disabled(),
        VMType::L1,
        &NativeCrypto,
        None,
    )
    .unwrap();
    vm.execute().unwrap()
}

#[derive(Clone, Copy, Debug)]
struct Slice {
    input: Word,
    output: Word,
}

fn evaluate(input: Word, prior: Option<Slice>) -> (Slice, bool) {
    // H* is pure and fixed for this fixture. No storage keys, gas, control
    // flow, account metadata or transaction effects come from the memo.
    if let Some(hit) = prior.filter(|s| s.input == input) {
        return (hit, true);
    }
    let mut output = input;
    for _ in 0..ROUNDS {
        output = Word(keccak256(&output.0).0);
    }
    (Slice { input, output }, false)
}

#[derive(Debug)]
struct Prediction {
    slices: Option<[Slice; 2]>,
    output: Vec<u8>,
    gas: u64,
    reused: usize,
}

fn read(view: &EthrexStateView, key: Word) -> ethrexdb::Result<Word> {
    Ok(view
        .storage_at_hashed(hash_address(&CONTRACT), hash_slot(&key.0))?
        .unwrap_or_default())
}

fn shadow(
    view: &EthrexStateView,
    prior: Option<[Slice; 2]>,
    overlap: bool,
) -> ethrexdb::Result<Prediction> {
    // Re-read the branch condition before scheduling either arm.
    let guard_gas = 21_000 + 3 + 2100 + 3 + 10;
    if read(view, Word::ZERO)? == Word::ZERO {
        return Ok(Prediction {
            slices: None,
            output: vec![],
            gas: guard_gas + 4,
            reused: 0,
        });
    }
    let indirect = || -> ethrexdb::Result<_> {
        let pointer = read(view, Word::from_u64(1))?;
        let input = read(view, pointer)?;
        Ok((pointer, evaluate(input, prior.map(|p| p[0]))))
    };
    let independent = || -> ethrexdb::Result<_> {
        Ok(evaluate(
            read(view, Word::from_u64(2))?,
            prior.map(|p| p[1]),
        ))
    };
    // A two-node dataflow graph. The second expression is ready even
    // while the first is waiting for its indirect slot. No BAL or hints.
    let ((pointer, (left, hit_l)), (right, hit_r)) = if overlap {
        std::thread::scope(|scope| -> ethrexdb::Result<_> {
            let pending = scope.spawn(indirect);
            let right = independent()?;
            Ok((pending.join().unwrap()?, right))
        })?
    } else {
        (indirect()?, independent()?)
    };
    // Replay gas in bytecode order. An alias warms one of the four SLOADs,
    // regardless of which worker read it first or which computations hit.
    let loads = if pointer <= Word::from_u64(2) {
        2 * 2100 + 100
    } else {
        3 * 2100
    };
    let gas = guard_gas + 1 + 6 + loads + 3 + 2 * ROUNDS as u64 * 46 + 3 + 10;
    let output = left
        .output
        .0
        .iter()
        .zip(right.output.0)
        .map(|(x, y)| x ^ y)
        .collect();
    Ok(Prediction {
        slices: Some([left, right]),
        output,
        gas,
        reused: hit_l as usize + hit_r as usize,
    })
}

fn update(parent: BlockId, id: u64, edits: &[(u64, u64)]) -> FlatBlockUpdate {
    let owner = hash_address(&CONTRACT);
    let slots = edits
        .iter()
        .map(|&(key, value)| {
            (
                hash_slot(&Word::from_u64(key).0),
                (value != 0).then(|| Word::from_u64(value)),
            )
        })
        .collect();
    FlatBlockUpdate {
        parent,
        block_number: parent.number + 1,
        block_hash: keccak256(&id.to_be_bytes()),
        accounts: vec![(
            owner,
            Some(ethrexdb::AccountState {
                nonce: 1,
                code_hash: keccak256(&bytecode()),
                ..Default::default()
            }),
        )],
        storage: vec![(owner, slots)],
        wiped_storages: vec![],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let db = ethrexdb::Database::create_v6(
        Arc::new(FaultInjectingMemoryStore::new()),
        Config::default()
            .async_checkpoint(false)
            .auto_checkpoint(false),
        BlockId::default(),
    )?;
    let initial = [(0, 1), (1, 3), (2, 22), (3, 33), (4, 33)];
    let parent = db
        .commit_flat_v2(update(db.head_block(), 0, &initial))?
        .visible
        .block;
    db.checkpoint_through(parent.hash)?;
    let base = db.begin_branch(At::Head, BranchLimits::default())?;
    let prior = shadow(&EthrexStateView::new(base.snapshot().clone()), None, false)?
        .slices
        .unwrap();
    let mut cases = 0;
    let mut hits = [0; 3];
    let mut reverts = 0;
    for guard in [0, 1, 9] {
        for pointer in 0..=5 {
            for right in [0, 22, 23] {
                for left in [0, 33, 34] {
                    cases += 1;
                    let edits = [(0, guard), (1, pointer), (2, right), (3, left)];
                    let branch = base.apply(&update(parent, cases, &edits))?;
                    let view = Arc::new(EthrexStateView::new(branch.snapshot().clone()));
                    let reference = execute(view.clone());
                    let reverted = guard == 0;
                    assert_eq!(
                        reference.result,
                        if reverted {
                            TxResult::Revert(VMError::RevertOpcode)
                        } else {
                            TxResult::Success
                        }
                    );
                    assert!(reference.logs.is_empty());
                    assert_eq!(reference.gas_refunded, 0);
                    assert_eq!(reference.gas_spent, reference.gas_used);
                    for (overlap, reuse) in
                        [(false, false), (true, false), (false, true), (true, true)]
                    {
                        let result = shadow(&view, reuse.then_some(prior), overlap)?;
                        assert_eq!(
                            result.output.as_slice(),
                            reference.output.as_ref(),
                            "{edits:?}"
                        );
                        assert_eq!(result.gas, reference.gas_used, "{edits:?}");
                        assert_eq!(result.slices.is_none(), reverted);
                        if overlap && reuse && !reverted {
                            hits[result.reused] += 1;
                        }
                    }
                    reverts += usize::from(reverted);
                }
            }
        }
    }
    assert_eq!(db.head_block(), parent);
    assert_eq!((cases, reverts, hits), (162, 54, [56, 44, 8]));
    println!(
        "{cases} LEVM cases, {} shadow comparisons, {reverts} reverts, 0/1/2 reused slices: {hits:?}",
        cases * 4
    );
    Ok(())
}
