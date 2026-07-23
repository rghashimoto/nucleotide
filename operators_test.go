package nucleotide

import (
	"testing"
)

func TestTwoPointCrossover(t *testing.T) {
	// Test on BitGenome
	p1 := BitGenome{true, true, true, true, true}
	p2 := BitGenome{false, false, false, false, false}
	c := TwoPointCrossover{}
	
	off1, off2 := c.Crossover(p1, p2)
	bg1 := off1.(BitGenome)
	bg2 := off2.(BitGenome)
	
	if len(bg1) != 5 || len(bg2) != 5 {
		t.Errorf("Expected offspring size 5, got %d and %d", len(bg1), len(bg2))
	}
	
	// Test on CategoricalGenome
	def := NewDefinition[TestEnv, struct{}]()
	l1 := def.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})
	l2 := def.AddLocus("L2", LocusBehavioral)
	l2.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})
	l3 := def.AddLocus("L3", LocusBehavioral)
	l3.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})
	
	cg1 := &CategoricalGenome[TestEnv, struct{}]{
		Definition:  def,
		GeneIndices: []int{0, 0, 0, 0},
	}
	cg2 := &CategoricalGenome[TestEnv, struct{}]{
		Definition:  def,
		GeneIndices: []int{0, 1, 1, 1},
	}
	
	o1, o2 := c.Crossover(cg1, cg2)
	cog1 := o1.(*CategoricalGenome[TestEnv, struct{}])
	cog2 := o2.(*CategoricalGenome[TestEnv, struct{}])
	
	if len(cog1.GeneIndices) != 4 || len(cog2.GeneIndices) != 4 {
		t.Error("TwoPointCrossover on CategoricalGenome failed")
	}
}

func TestUniformCrossover(t *testing.T) {
	p1 := BitGenome{true, true, true, true, true}
	p2 := BitGenome{false, false, false, false, false}
	c := UniformCrossover{Probability: 0.5}
	
	off1, off2 := c.Crossover(p1, p2)
	bg1 := off1.(BitGenome)
	bg2 := off2.(BitGenome)
	
	if len(bg1) != 5 || len(bg2) != 5 {
		t.Error("UniformCrossover failed")
	}
}

func TestArithmeticCrossover(t *testing.T) {
	p1 := FloatGenome{1.0, 2.0, 3.0}
	p2 := FloatGenome{3.0, 4.0, 5.0}
	c := ArithmeticCrossover{Alpha: 0.5}
	
	off1, off2 := c.Crossover(p1, p2)
	fg1 := off1.(FloatGenome)
	fg2 := off2.(FloatGenome)
	
	// Value should be 0.5 * 1.0 + 0.5 * 3.0 = 2.0
	if fg1[0] != 2.0 || fg2[0] != 2.0 {
		t.Errorf("ArithmeticCrossover failed: expected 2.0, got %f and %f", fg1[0], fg2[0])
	}
}

func TestGaussianMutator(t *testing.T) {
	g := FloatGenome{0.0, 0.0, 0.0}
	m := GaussianMutator{Probability: 1.0, StdDev: 1.0}
	mutated := m.Mutate(g).(FloatGenome)
	
	allZero := true
	for _, val := range mutated {
		if val != 0.0 {
			allZero = false
		}
	}
	if allZero {
		t.Error("GaussianMutator failed to mutate values")
	}
}

func TestCategoricalCreepMutator(t *testing.T) {
	def := NewDefinition[TestEnv, struct{}]()
	l1 := def.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})
	l1.AddGene("G2", func(ctx Context[TestEnv, struct{}]) {})
	l1.AddGene("G3", func(ctx Context[TestEnv, struct{}]) {})
	
	g := &CategoricalGenome[TestEnv, struct{}]{
		Definition:  def,
		GeneIndices: []int{0, 1}, // index 1 is locus L1 with current gene G2 (idx 1)
	}
	
	m := CategoricalCreepMutator{Probability: 1.0}
	mutated := m.Mutate(g).(*CategoricalGenome[TestEnv, struct{}])
	
	// The mutated index at index 1 should be either 0 (G1) or 2 (G3)
	mutIdx := mutated.GeneIndices[1]
	if mutIdx != 0 && mutIdx != 2 {
		t.Errorf("CategoricalCreepMutator failed: expected index 0 or 2, got %d", mutIdx)
	}
}

func TestBitFlipMutator(t *testing.T) {
	g := BitGenome{false, false, false}
	m := BitFlipMutator{Probability: 1.0}
	mutated := m.Mutate(g).(BitGenome)
	for _, b := range mutated {
		if !b {
			t.Error("BitFlipMutator failed to flip bits")
		}
	}
}

func TestSwapCategoricalMutator(t *testing.T) {
	// 1. Setup definition with 2 compatible loci (each has 3 possible genes)
	defCompat := NewDefinition[TestEnv, struct{}]()
	l1 := defCompat.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})
	l1.AddGene("G2", func(ctx Context[TestEnv, struct{}]) {})
	l1.AddGene("G3", func(ctx Context[TestEnv, struct{}]) {})

	l2 := defCompat.AddLocus("L2", LocusBehavioral)
	l2.AddGene("G4", func(ctx Context[TestEnv, struct{}]) {})
	l2.AddGene("G5", func(ctx Context[TestEnv, struct{}]) {})
	l2.AddGene("G6", func(ctx Context[TestEnv, struct{}]) {})

	// Exclude default config locus to keep only L1 and L2
	defCompat.Loci = []*Locus[TestEnv, struct{}]{l1, l2}

	gCompat := &CategoricalGenome[TestEnv, struct{}]{
		Definition:  defCompat,
		GeneIndices: []int{0, 2}, // L1 = G1 (idx 0), L2 = G6 (idx 2)
	}

	m := SwapCategoricalMutator{Probability: 1.0}

	mutatedCompat := m.Mutate(gCompat).(*CategoricalGenome[TestEnv, struct{}])

	// Original should be unchanged (no parent mutation)
	if gCompat.GeneIndices[0] != 0 || gCompat.GeneIndices[1] != 2 {
		t.Errorf("SwapCategoricalMutator mutated parent in-place. Expected [0, 2], got %v", gCompat.GeneIndices)
	}

	// Output should be swapped: [2, 0]
	if mutatedCompat.GeneIndices[0] != 2 || mutatedCompat.GeneIndices[1] != 0 {
		t.Errorf("Expected swapped indices [2, 0], got %v", mutatedCompat.GeneIndices)
	}

	// 2. Setup definition with incompatible loci
	defIncompat := NewDefinition[TestEnv, struct{}]()
	l3 := defIncompat.AddLocus("L3", LocusBehavioral)
	l3.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})
	l3.AddGene("G2", func(ctx Context[TestEnv, struct{}]) {}) // L3 has 2 genes (indices 0, 1)

	l4 := defIncompat.AddLocus("L4", LocusBehavioral)
	l4.AddGene("G4", func(ctx Context[TestEnv, struct{}]) {})
	l4.AddGene("G5", func(ctx Context[TestEnv, struct{}]) {})
	l4.AddGene("G6", func(ctx Context[TestEnv, struct{}]) {})
	l4.AddGene("G7", func(ctx Context[TestEnv, struct{}]) {})
	l4.AddGene("G8", func(ctx Context[TestEnv, struct{}]) {}) // L4 has 5 genes (indices 0..4)

	// Exclude default config locus
	defIncompat.Loci = []*Locus[TestEnv, struct{}]{l3, l4}

	gIncompat := &CategoricalGenome[TestEnv, struct{}]{
		Definition:  defIncompat,
		GeneIndices: []int{0, 4}, // L3 = G1 (idx 0), L4 = G8 (idx 4)
	}

	mutatedIncompat := m.Mutate(gIncompat).(*CategoricalGenome[TestEnv, struct{}])

	// Swapping should be rejected because idx 4 is incompatible with L3 (max genes: 2)
	if mutatedIncompat.GeneIndices[0] != 0 || mutatedIncompat.GeneIndices[1] != 4 {
		t.Errorf("Expected incompatible swap to be rejected. Got %v, expected [0, 4]", mutatedIncompat.GeneIndices)
	}

	// 3. Setup test with immutable loci
	defImmutable := NewDefinition[TestEnv, struct{}]()
	l5 := defImmutable.AddLocus("L5", LocusBehavioral)
	l5.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})
	l5.AddGene("G2", func(ctx Context[TestEnv, struct{}]) {})

	l6 := defImmutable.AddLocus("L6", LocusBehavioral)
	l6.Type = LocusBehavioral
	l6.Immutable = true // L6 is immutable
	l6.AddGene("G3", func(ctx Context[TestEnv, struct{}]) {})
	l6.AddGene("G4", func(ctx Context[TestEnv, struct{}]) {})

	// Exclude default config locus
	defImmutable.Loci = []*Locus[TestEnv, struct{}]{l5, l6}

	gImmutable := &CategoricalGenome[TestEnv, struct{}]{
		Definition:  defImmutable,
		GeneIndices: []int{0, 1},
	}

	mutatedImmutable := m.Mutate(gImmutable).(*CategoricalGenome[TestEnv, struct{}])

	// Swapping should be rejected because one locus is immutable
	if mutatedImmutable.GeneIndices[0] != 0 || mutatedImmutable.GeneIndices[1] != 1 {
		t.Errorf("Expected swap with immutable locus to be rejected. Got %v, expected [0, 1]", mutatedImmutable.GeneIndices)
	}
}

func TestPointerAdaptiveMutator(t *testing.T) {
	// Initialize a BitGenome and a pointer to a float64
	g := BitGenome{false, false, false}
	probVal := 0.0
	probPtr := &probVal

	base := BitFlipMutator{Probability: 0.5} // default base probability is 0.5
	wrapper := NewPointerAdaptiveMutator(base, probPtr)

	// Case 1: prob = 0.0 -> no mutation
	mutated1 := wrapper.Mutate(g).(BitGenome)
	for _, b := range mutated1 {
		if b {
			t.Error("PointerAdaptiveMutator: bits mutated with 0.0 probability")
		}
	}

	// Case 2: update prob = 1.0 -> all mutated
	*probPtr = 1.0
	mutated2 := wrapper.Mutate(g).(BitGenome)
	for _, b := range mutated2 {
		if !b {
			t.Error("PointerAdaptiveMutator: bits failed to mutate with 1.0 probability")
		}
	}
}


