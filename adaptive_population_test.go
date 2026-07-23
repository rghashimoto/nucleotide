package nucleotide

import (
	"testing"
)

type AdaptivePopTestState struct{}

func TestDiversitySigmoidPopulationController(t *testing.T) {
	target := 0.3
	sensitivity := 10.0
	base := 100
	minSize := 20
	maxSize := 200

	ctrl := NewDiversitySigmoidPopulationController[TestEnv, AdaptivePopTestState](target, sensitivity, base, minSize, maxSize)

	// Mock an engine
	config := EngineConfig[TestEnv, AdaptivePopTestState]{
		PopulationSize: base,
		FitnessFunc: func(g Genome, env TestEnv) []float64 {
			return []float64{0.0}
		},
	}
	engine, err := NewEngine(config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// 1. Low diversity (identical genomes -> 0.0 diversity) -> should return size close to MaxSize
	engine.Population = make(Population[TestEnv, AdaptivePopTestState], 10)
	for i := range engine.Population {
		bg := make(BitGenome, 10)
		engine.Population[i] = NewIndividual[TestEnv, AdaptivePopTestState](bg)
	}

	sizeLow := ctrl.GetPopulationSize(engine)
	if sizeLow < 180 {
		t.Errorf("Expected low diversity to return size close to MaxSize %d. Got %d", maxSize, sizeLow)
	}
	if sizeLow > maxSize {
		t.Errorf("Expected size to be bounded by MaxSize %d, got %d", maxSize, sizeLow)
	}

	// 2. High diversity -> should return size close to MinSize
	for i := range engine.Population {
		bg := make(BitGenome, 10)
		for j := range bg {
			bg[j] = (i%2 == 0) // alternating genomes for heterogeneity
		}
		engine.Population[i] = NewIndividual[TestEnv, AdaptivePopTestState](bg)
	}

	sizeHigh := ctrl.GetPopulationSize(engine)
	if sizeHigh > 50 {
		t.Errorf("Expected high diversity to return size close to MinSize %d. Got %d", minSize, sizeHigh)
	}
	if sizeHigh < minSize {
		t.Errorf("Expected size to be bounded by MinSize %d, got %d", minSize, sizeHigh)
	}
}

func TestDiversityThresholdPopulationController(t *testing.T) {
	ctrl := NewDiversityThresholdPopulationController[TestEnv, AdaptivePopTestState](0.2, 0.4, 1.5, 0.5, 50)

	config := EngineConfig[TestEnv, AdaptivePopTestState]{
		PopulationSize: 100,
		FitnessFunc: func(g Genome, env TestEnv) []float64 {
			return []float64{0.0}
		},
	}
	engine, err := NewEngine(config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// Low diversity scenario (diversity = 0.0 < 0.2) -> size should increase by 1.5x (100 -> 150)
	engine.Population = make(Population[TestEnv, AdaptivePopTestState], 10)
	for i := range engine.Population {
		bg := make(BitGenome, 10)
		engine.Population[i] = NewIndividual[TestEnv, AdaptivePopTestState](bg)
	}

	size := ctrl.GetPopulationSize(engine)
	if size != 150 {
		t.Errorf("Expected size to increase to 150, got %d", size)
	}

	// High diversity scenario (diversity = 0.8 > 0.6) -> size should decrease by 0.5x (100 -> 50)
	for i := range engine.Population {
		bg := make(BitGenome, 10)
		for j := range bg {
			bg[j] = (i%2 == 0)
		}
		engine.Population[i] = NewIndividual[TestEnv, AdaptivePopTestState](bg)
	}
	size = ctrl.GetPopulationSize(engine)
	if size != 50 {
		t.Errorf("Expected size to decrease to 50, got %d", size)
	}

	// High diversity scenario with a small population size -> should not drop below BaselineSize
	engine.Config.PopulationSize = 60
	size = ctrl.GetPopulationSize(engine)
	if size != 50 {
		t.Errorf("Expected size to drop to baseline 50, got %d", size)
	}
}

func TestStagnationPopulationController(t *testing.T) {
	limit := 3
	inc := 1.2
	dec := 0.0 // instant reset
	baseline := 50

	ctrl := NewStagnationPopulationController[TestEnv, AdaptivePopTestState](limit, inc, dec, baseline)

	config := EngineConfig[TestEnv, AdaptivePopTestState]{
		PopulationSize: 100,
		FitnessFunc: func(g Genome, env TestEnv) []float64 {
			return []float64{0.0}
		},
	}
	engine, err := NewEngine(config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// Gen 0: Initialise population
	bg := make(BitGenome, 10)
	engine.Population = Population[TestEnv, AdaptivePopTestState]{
		NewIndividual[TestEnv, AdaptivePopTestState](bg),
	}
	engine.Population[0].Fitness = []float64{10.0}

	// First call initializes lastBestFitness
	size := ctrl.GetPopulationSize(engine)
	if size != 100 {
		t.Errorf("Expected initial size 100, got %d", size)
	}

	// Gen 1: No improvement (stagnationCount = 1)
	engine.Population[0].Fitness = []float64{10.0}
	size = ctrl.GetPopulationSize(engine)
	if size != 100 {
		t.Errorf("Expected stagnant size to remain 100 on gen 1, got %d", size)
	}

	// Gen 2: No improvement (stagnationCount = 2)
	size = ctrl.GetPopulationSize(engine)
	if size != 100 {
		t.Errorf("Expected stagnant size to remain 100 on gen 2, got %d", size)
	}

	// Gen 3: No improvement -> hits limit 3 -> size should increase by 1.2x (100 -> 120)
	size = ctrl.GetPopulationSize(engine)
	if size != 120 {
		t.Errorf("Expected stagnant size to increase to 120 on gen 3, got %d", size)
	}

	// Gen 4: Improvement (stagnationCount reset, size reset to BaselineSize 50 because dec=0.0)
	engine.Population[0].Fitness = []float64{15.0}
	size = ctrl.GetPopulationSize(engine)
	if size != 50 {
		t.Errorf("Expected size to reset to baseline 50 after improvement, got %d", size)
	}
}

func TestTemporalSchedulePopulationController(t *testing.T) {
	// 1. Linear
	ctrlLinear := NewTemporalSchedulePopulationController[TestEnv, AdaptivePopTestState](PopulationScheduleLinear, 100, 200, 0)
	config := EngineConfig[TestEnv, AdaptivePopTestState]{
		PopulationSize: 100,
		MaxGenerations: 10,
		FitnessFunc: func(g Genome, env TestEnv) []float64 {
			return []float64{0.0}
		},
	}
	engine, err := NewEngine(config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// Generation 0: Should return InitialSize (100)
	engine.Generation = 0
	if size := ctrlLinear.GetPopulationSize(engine); size != 100 {
		t.Errorf("Linear: expected 100 at gen 0, got %d", size)
	}

	// Generation 5 (50% progress): Should return 150
	engine.Generation = 5
	if size := ctrlLinear.GetPopulationSize(engine); size != 150 {
		t.Errorf("Linear: expected 150 at gen 5, got %d", size)
	}

	// Generation 10 (100% progress): Should return TargetSize (200)
	engine.Generation = 10
	if size := ctrlLinear.GetPopulationSize(engine); size != 200 {
		t.Errorf("Linear: expected 200 at gen 10, got %d", size)
	}

	// 2. Exponential
	ctrlExp := NewTemporalSchedulePopulationController[TestEnv, AdaptivePopTestState](PopulationScheduleExponential, 10, 1000, 0)
	engine.Generation = 5 // progress 0.5 -> exponential path: 10 * sqrt(100) = 100
	if size := ctrlExp.GetPopulationSize(engine); size != 100 {
		t.Errorf("Exponential: expected 100 at gen 5 (0.5 progress), got %d", size)
	}

	// 3. Cosine
	ctrlCos := NewTemporalSchedulePopulationController[TestEnv, AdaptivePopTestState](PopulationScheduleCosine, 200, 100, 10)
	// At cycleGen 0: Cos(0) = 1.0 -> 100 + 0.5*(200-100)*(1.0+1.0) = 200
	engine.Generation = 0
	if size := ctrlCos.GetPopulationSize(engine); size != 200 {
		t.Errorf("Cosine: expected 200 at gen 0, got %d", size)
	}

	// At cycleGen 5 (halfway): Cos(pi/2) = 0 -> 100 + 0.5*(200-100)*(1.0) = 150
	// Wait, our code has cycleGen = 5, cycleLen = 10, denom = 9. So Cos(pi * 5 / 9) != 0.
	// Let's test bounds:
	// At cycleGen = cycleLen-1 (9) -> Cos(pi) = -1.0 -> 100 + 0 = 100
	engine.Generation = 9
	if size := ctrlCos.GetPopulationSize(engine); size != 100 {
		t.Errorf("Cosine: expected 100 at gen 9, got %d", size)
	}
}

func TestCallbackPopulationController(t *testing.T) {
	cb := func(e *Engine[TestEnv, AdaptivePopTestState]) int {
		return 42
	}
	ctrl := NewCallbackPopulationController[TestEnv, AdaptivePopTestState](cb)

	config := EngineConfig[TestEnv, AdaptivePopTestState]{
		PopulationSize: 100,
		FitnessFunc: func(g Genome, env TestEnv) []float64 {
			return []float64{0.0}
		},
	}
	engine, err := NewEngine(config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	if size := ctrl.GetPopulationSize(engine); size != 42 {
		t.Errorf("Expected custom callback size 42, got %d", size)
	}
}

func TestAdaptivePopulationSize_IntegrationAndClamping(t *testing.T) {
	def := NewDefinition[TestEnv, struct{}]()
	l1 := def.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})

	cb := func(e *Engine[TestEnv, struct{}]) int {
		if e.Generation == 0 {
			return 5 // lower than min size bound (10)
		}
		return 150 // higher than max size bound (100)
	}

	ctrl := NewCallbackPopulationController[TestEnv, struct{}](cb)

	config := EngineConfig[TestEnv, struct{}]{
		PopulationSize:       50,
		MaxGenerations:       2,
		AdaptivePopulation:   true,
		MinPopulationSize:    10,
		MaxPopulationSize:    100,
		PopulationController: ctrl,
		FitnessFunc: func(g Genome, env TestEnv) []float64 {
			return []float64{1.0}
		},
		Selector:     GenericTournamentSelector[TestEnv, struct{}]{Size: 3},
		Crossoverers: []WeightedCrossoverer{{Crossoverer: SinglePointCrossover{}}},
		Mutators:     []WeightedMutator{{Mutator: CategoricalMutator{Probability: 0.1}}},
		Elitism:      1,
		Silent:       true,
	}

	engine, err := NewEngine[TestEnv, struct{}](config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// Run step 1: callback returns 5, clamped to MinPopulationSize 10
	err = engine.Step(def)
	if err != nil {
		t.Fatalf("Step failed: %v", err)
	}

	if engine.Config.PopulationSize != 10 {
		t.Errorf("Expected population size clamped to MinPopulationSize (10), got %d", engine.Config.PopulationSize)
	}
	if len(engine.Population) != 10 {
		t.Errorf("Expected active population length to be 10, got %d", len(engine.Population))
	}

	// Run step 2: callback returns 150, clamped to MaxPopulationSize 100
	err = engine.Step(def)
	if err != nil {
		t.Fatalf("Step failed: %v", err)
	}

	if engine.Config.PopulationSize != 100 {
		t.Errorf("Expected population size clamped to MaxPopulationSize (100), got %d", engine.Config.PopulationSize)
	}
	if len(engine.Population) != 100 {
		t.Errorf("Expected active population length to be 100, got %d", len(engine.Population))
	}
}

func TestAdaptivePopulationSize_NSGA2Integration(t *testing.T) {
	def := NewDefinition[TestEnv, struct{}]()
	l1 := def.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[TestEnv, struct{}]) {})

	cb := func(e *Engine[TestEnv, struct{}]) int {
		if e.Generation == 0 {
			return 20
		}
		return 30
	}

	ctrl := NewCallbackPopulationController[TestEnv, struct{}](cb)

	// NSGA-II uses ObjectiveDirections with length > 1
	config := EngineConfig[TestEnv, struct{}]{
		PopulationSize:       20,
		MaxGenerations:       2,
		AdaptivePopulation:   true,
		MinPopulationSize:    10,
		MaxPopulationSize:    100,
		PopulationController: ctrl,
		FitnessFunc: func(g Genome, env TestEnv) []float64 {
			return []float64{1.0, 2.0} // Multi-objective
		},
		ObjectiveDirections: []ObjectiveDirection{Maximize, Maximize},
		Selector:            GenericTournamentSelector[TestEnv, struct{}]{Size: 3},
		Crossoverers:        []WeightedCrossoverer{{Crossoverer: SinglePointCrossover{}}},
		Mutators:            []WeightedMutator{{Mutator: CategoricalMutator{Probability: 0.1}}},
		Elitism:             1,
		Silent:              true,
	}

	engine, err := NewEngine[TestEnv, struct{}](config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// Verify strategy is NSGA-II
	if _, ok := engine.Config.Strategy.(*NSGA2Generation[TestEnv, struct{}]); !ok {
		t.Fatalf("Expected strategy to be NSGA2Generation, got %T", engine.Config.Strategy)
	}

	// Run step 1: population size remains 20
	err = engine.Step(def)
	if err != nil {
		t.Fatalf("Step 1 failed: %v", err)
	}

	if engine.Config.PopulationSize != 20 {
		t.Errorf("Expected population size to be 20, got %d", engine.Config.PopulationSize)
	}
	if len(engine.Population) != 20 {
		t.Errorf("Expected population size to be 20, got %d", len(engine.Population))
	}

	// Run step 2: callback returns 30. Step 2 will adjust size to 30.
	err = engine.Step(def)
	if err != nil {
		t.Fatalf("Step 2 failed: %v", err)
	}

	if engine.Config.PopulationSize != 30 {
		t.Errorf("Expected population size to be adjusted to 30, got %d", engine.Config.PopulationSize)
	}
	if len(engine.Population) != 30 {
		t.Errorf("Expected NSGA2 to dynamically resize population to 30, got %d", len(engine.Population))
	}
}
