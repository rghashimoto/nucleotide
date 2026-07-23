package nucleotide

import (
	"sync"
	"sync/atomic"
	"testing"
)

type CacheTestEnv struct{}

func TestFitnessCache_MemoizationAndSkip(t *testing.T) {
	def := NewDefinition[CacheTestEnv, struct{}]()
	l1 := def.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[CacheTestEnv, struct{}]) {})

	var evalCount int64

	config := EngineConfig[CacheTestEnv, struct{}]{
		PopulationSize:     4,
		MaxGenerations:     1,
		EnableFitnessCache: true,
		FitnessFunc: func(g Genome, env CacheTestEnv) []float64 {
			atomic.AddInt64(&evalCount, 1)
			return []float64{100.0}
		},
		Selector:     GenericTournamentSelector[CacheTestEnv, struct{}]{Size: 3},
		Crossoverers: []WeightedCrossoverer{{Crossoverer: SinglePointCrossover{}}},
		Mutators:     []WeightedMutator{{Mutator: CategoricalMutator{Probability: 0.0}}}, // no mutations to keep them identical
		Elitism:      1,
		Silent:       true,
	}

	engine, err := NewEngine[CacheTestEnv, struct{}](config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// Create 4 individuals, all identical (using G1)
	engine.Population = make(Population[CacheTestEnv, struct{}], 4)
	for i := range engine.Population {
		g := &CategoricalGenome[CacheTestEnv, struct{}]{
			Definition:  def,
			GeneIndices: []int{0, 0},
		}
		engine.Population[i] = NewIndividual[CacheTestEnv, struct{}](g)
	}

	// Evaluate. Because all 4 individuals are identical, FitnessFunc should be called exactly ONCE.
	engine.evaluate()

	count := atomic.LoadInt64(&evalCount)
	if count != 1 {
		t.Errorf("Expected FitnessFunc to be called exactly 1 time, got %d", count)
	}

	for _, ind := range engine.Population {
		if len(ind.Fitness) != 1 || ind.Fitness[0] != 100.0 {
			t.Errorf("Expected fitness to be [100.0], got %v", ind.Fitness)
		}
	}
}

func TestFitnessCache_MultiObjective(t *testing.T) {
	def := NewDefinition[CacheTestEnv, struct{}]()
	l1 := def.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[CacheTestEnv, struct{}]) {})

	config := EngineConfig[CacheTestEnv, struct{}]{
		PopulationSize:     2,
		EnableFitnessCache: true,
		FitnessFunc: func(g Genome, env CacheTestEnv) []float64 {
			return []float64{10.0, 20.0}
		},
		Silent: true,
	}

	engine, err := NewEngine[CacheTestEnv, struct{}](config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	ind1 := NewIndividual[CacheTestEnv, struct{}](&CategoricalGenome[CacheTestEnv, struct{}]{Definition: def, GeneIndices: []int{0, 0}})
	ind2 := NewIndividual[CacheTestEnv, struct{}](&CategoricalGenome[CacheTestEnv, struct{}]{Definition: def, GeneIndices: []int{0, 0}})

	engine.EvaluateIndividual(ind1)
	engine.EvaluateIndividual(ind2)

	if len(ind2.Fitness) != 2 || ind2.Fitness[0] != 10.0 || ind2.Fitness[1] != 20.0 {
		t.Errorf("Expected cached multi-objective fitness [10.0, 20.0], got %v", ind2.Fitness)
	}
}

func TestFitnessCache_ConcurrentSafety(t *testing.T) {
	def := NewDefinition[CacheTestEnv, struct{}]()
	l1 := def.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[CacheTestEnv, struct{}]) {})

	config := EngineConfig[CacheTestEnv, struct{}]{
		PopulationSize:         100,
		EnableFitnessCache:     true,
		DisableParallelFitness: false, // active concurrency
		ConcurrencyLimit:       8,
		FitnessFunc: func(g Genome, env CacheTestEnv) []float64 {
			return []float64{50.0}
		},
		Silent: true,
	}

	engine, err := NewEngine[CacheTestEnv, struct{}](config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// Create 100 identical individuals
	engine.Population = make(Population[CacheTestEnv, struct{}], 100)
	for i := range engine.Population {
		g := &CategoricalGenome[CacheTestEnv, struct{}]{
			Definition:  def,
			GeneIndices: []int{0, 0},
		}
		engine.Population[i] = NewIndividual[CacheTestEnv, struct{}](g)
	}

	// Concurrent evaluation of identical genomes
	var wg sync.WaitGroup
	wg.Add(5)
	for i := 0; i < 5; i++ {
		go func() {
			defer wg.Done()
			engine.evaluate()
		}()
	}
	wg.Wait()

	for _, ind := range engine.Population {
		if len(ind.Fitness) != 1 || ind.Fitness[0] != 50.0 {
			t.Errorf("Expected fitness 50.0, got %v", ind.Fitness)
		}
	}
}

func TestGenomeToKey(t *testing.T) {
	// 1. BitGenome
	gBit1 := BitGenome{true, false, true}
	gBit2 := BitGenome{true, false, true}
	gBit3 := BitGenome{true, true, true}

	if genomeToKey(gBit1) != genomeToKey(gBit2) {
		t.Errorf("Expected same key for identical BitGenome")
	}
	if genomeToKey(gBit1) == genomeToKey(gBit3) {
		t.Errorf("Expected different key for different BitGenome")
	}

	// 2. FloatGenome
	gFloat1 := FloatGenome{1.23, 4.56}
	gFloat2 := FloatGenome{1.23, 4.56}
	gFloat3 := FloatGenome{1.23, 4.57}

	if genomeToKey(gFloat1) != genomeToKey(gFloat2) {
		t.Errorf("Expected same key for identical FloatGenome")
	}
	if genomeToKey(gFloat1) == genomeToKey(gFloat3) {
		t.Errorf("Expected different key for different FloatGenome")
	}

	// 3. SequenceGenome
	gSeq1 := SequenceGenome{0, 2, 1}
	gSeq2 := SequenceGenome{0, 2, 1}
	gSeq3 := SequenceGenome{0, 1, 2}

	if genomeToKey(gSeq1) != genomeToKey(gSeq2) {
		t.Errorf("Expected same key for identical SequenceGenome")
	}
	if genomeToKey(gSeq1) == genomeToKey(gSeq3) {
		t.Errorf("Expected different key for different SequenceGenome")
	}

	// 4. CompositeGenome
	gComp1 := CompositeGenome{"a": gBit1, "b": gSeq1}
	gComp2 := CompositeGenome{"b": gSeq1, "a": gBit1} // different order of map keys
	gComp3 := CompositeGenome{"a": gBit1, "b": gSeq3}

	if genomeToKey(gComp1) != genomeToKey(gComp2) {
		t.Errorf("Expected same key for CompositeGenome regardless of map traversal order")
	}
	if genomeToKey(gComp1) == genomeToKey(gComp3) {
		t.Errorf("Expected different key for different CompositeGenome")
	}
}
