package nucleotide

import (
	"sync"
	"testing"
)

type ResourceEnv struct {
	mu               sync.Mutex
	Resources        float64
	MaxResources     float64
	RegenerationRate float64
	StartTicks       int
	EndTicks         int
}

// Ensure it implements GenerationStartHook
func (e *ResourceEnv) OnGenerationStart(generation int, pop Population[*ResourceEnv, struct{}]) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.StartTicks++
}

// Ensure it implements GenerationEndHook
func (e *ResourceEnv) OnGenerationEnd(generation int, pop Population[*ResourceEnv, struct{}]) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.EndTicks++
	e.Resources += e.RegenerationRate
	if e.Resources > e.MaxResources {
		e.Resources = e.MaxResources
	}
}

func TestDynamicEnvironment_Lifecycle(t *testing.T) {
	// Initialize environment with 5.0 resources, 3.0 regeneration rate, and 10.0 maximum resources.
	env := &ResourceEnv{
		Resources:        5.0,
		MaxResources:     10.0,
		RegenerationRate: 3.0,
	}

	def := NewDefinition[*ResourceEnv, struct{}]()
	l := def.AddLocus("L1", LocusBehavioral)
	l.AddGene("G1", func(ctx Context[*ResourceEnv, struct{}]) {})

	fitnessFunc := func(g Genome, e *ResourceEnv) []float64 {
		e.mu.Lock()
		defer e.mu.Unlock()

		// Each individual tries to consume 1.0 resource from the environment.
		// If resource is available, fitness is 10.0 and resource decreases.
		// Otherwise, fitness is 1.0 (penalty).
		if e.Resources >= 1.0 {
			e.Resources -= 1.0
			return []float64{10.0}
		}
		return []float64{1.0}
	}

	config := EngineConfig[*ResourceEnv, struct{}]{
		PopulationSize: 10,
		MaxGenerations: 3,
		FitnessFunc:    fitnessFunc,
		Selector:       GenericTournamentSelector[*ResourceEnv, struct{}]{Size: 2},
		Env:            env,
		Strategy:       &StandardGeneration[*ResourceEnv, struct{}]{},
	}

	engine, err := NewEngine(config)
	if err != nil {
		t.Fatalf("Failed to create Engine with dynamic environment: %v", err)
	}

	_, err = engine.Run(def)
	if err != nil {
		t.Fatalf("Engine Run failed: %v", err)
	}

	// Verify lifecycle ticks
	// MaxGenerations = 3, so:
	// - Generation 0: StartTicks -> 1. Evaluate: 5 consume, 5 get none. Resources = 0. EndTicks -> 1, Resources = 3.
	// - Generation 1: StartTicks -> 2. Evaluate: 3 consume, 7 get none. Resources = 0. EndTicks -> 2, Resources = 3.
	// - Generation 2: StartTicks -> 3. Evaluate: 3 consume, 7 get none. Resources = 0. EndTicks -> 3, Resources = 3.
	if env.StartTicks != 3 {
		t.Errorf("Expected StartTicks = 3, got %d", env.StartTicks)
	}
	if env.EndTicks != 3 {
		t.Errorf("Expected EndTicks = 3, got %d", env.EndTicks)
	}

	// Final resource level should be 3.0 (from the generation 2 end tick regeneration)
	if env.Resources != 3.0 {
		t.Errorf("Expected final Resources = 3.0, got %f", env.Resources)
	}
}
