/-
  Abstract write contract for a single copy-on-write checkpoint.
  A page value includes all its bytes. Missing pages read as none.
  Root slots are separate from the data and allocator pages below.
  See tests/checkpoint_power.rs for the executable preconditions.
-/
namespace Checkpoint

abbrev Media (Page : Type) := Nat → Option Page

structure Root (Page : Type) where
  generation : Nat
  nextId : Nat
  needs : Nat → Prop
  expected : Nat → Page
  bounded : ∀ p, needs p → p < nextId

variable {Page : Type}

def Complete (r : Root Page) (disk : Media Page) : Prop :=
  ∀ p, r.needs p → disk p = some (r.expected p)

/-- A power cut can leave arbitrary values (including torn pages) on any
    subset of the destinations. The allocator must exclude protected pages. -/
structure Permitted (old : Root Page) (before after : Media Page) : Prop where
  preserved : ∀ p, old.needs p → after p = before p

theorem permitted_of_disjoint {old : Root Page} {before after : Media Page}
    (written : Nat → Prop)
    (cow : ∀ p, written p → ¬old.needs p)
    (frame : ∀ p, ¬written p → after p = before p) :
    Permitted old before after :=
  ⟨fun p live => frame p (fun w => cow p w live)⟩

/-- Any finite prefix of permitted data writes preserves the active root.
    Includes the empty prefix and crashes before the first sync returns. -/
inductive Writes (old : Root Page) (before : Media Page) : Media Page → Prop
  | start : Writes old before before
  | step {d d'} : Writes old before d → Permitted old d d' → Writes old before d'

theorem data_preserves {old : Root Page} {before after : Media Page}
    (initial : Complete old before) (ws : Writes old before after) :
    Complete old after := by
  induction ws with
  | start => exact initial
  | step _ allowed ih =>
    intro p live
    exact (allowed.preserved p live).trans (ih p live)

/-- The active slot remains intact. The other slot may decode to an older
    generation, fail to decode, or decode to the complete new header.
    Undetected fabrication of a newer valid header is outside the model. -/
def AllowedSlot (old target : Root Page) (slot : Option (Root Page)) : Prop :=
  ∀ r, slot = some r → r.generation ≤ old.generation ∨ r = target

def winner (old : Root Page) (slot : Option (Root Page)) : Root Page :=
  match slot with
  | none => old
  | some r => if old.generation < r.generation then r else old

/-- The publication precondition requires all dependencies already on stable
    media at barrier one. No further ordinary writes occur before barrier two. -/
theorem during_publication {old target : Root Page} {before stable : Media Page}
    (initial : Complete old before) (ws : Writes old before stable)
    (ready : Complete target stable) (slot : Option (Root Page))
    (tear : AllowedSlot old target slot) :
    (winner old slot = old ∨ winner old slot = target) ∧
      Complete (winner old slot) stable := by
  have safe := data_preserves initial ws
  cases slot with
  | none => exact ⟨Or.inl rfl, safe⟩
  | some r =>
    simp only [winner]
    split
    · next newer =>
      have eq := (tear r rfl).resolve_left (Nat.not_le_of_gt newer)
      subst r
      exact ⟨Or.inr rfl, ready⟩
    · exact ⟨Or.inl rfl, safe⟩

def truncate (disk : Media Page) (n : Nat) : Media Page :=
  fun p => if p < n then disk p else none

theorem tail_safe {r : Root Page} {disk : Media Page} {n : Nat}
    (safe : Complete r disk) (bound : r.nextId ≤ n) : Complete r (truncate disk n) := by
  intro p live
  unfold truncate
  rw [if_pos (Nat.lt_of_lt_of_le (r.bounded p live) bound)]
  exact safe p live

/-- A successful second sync leaves the new slot durable. A subsequent
    truncation respecting both root bounds preserves the fallback as well. -/
theorem published {old target : Root Page} {before stable : Media Page} {n : Nat}
    (initial : Complete old before) (ws : Writes old before stable)
    (ready : Complete target stable) (newer : target.generation = old.generation + 1)
    (fallbackBound : old.nextId ≤ n) (targetBound : target.nextId ≤ n) :
    winner old (some target) = target ∧ Complete target (truncate stable n) ∧
      Complete old (truncate stable n) := by
  have gt : old.generation < target.generation := newer.symm ▸ Nat.lt_succ_self _
  exact ⟨if_pos gt, tail_safe ready targetBound,
    tail_safe (data_preserves initial ws) fallbackBound⟩

end Checkpoint

#print axioms Checkpoint.permitted_of_disjoint
#print axioms Checkpoint.during_publication
#print axioms Checkpoint.published
