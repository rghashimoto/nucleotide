package nucleotide

import (
	"testing"
)

type TestWindowEnv struct {
	windowSize int
}

func (e *TestWindowEnv) SetWindowSize(size int) {
	e.windowSize = size
}

func TestLinearDecayWindowController(t *testing.T) {
	ctrl := NewLinearDecayWindowController[any, struct{}](10, 100, 10)

	// Gen 0: 0% progress -> start size (10)
	s0 := ctrl.GetWindowSize(0, 1.0)
	if s0 != 10 {
		t.Errorf("Expected size 10 at gen 0, got %d", s0)
	}

	// Gen 5: 50% progress -> 10 + 0.5*(100-10) = 55
	s5 := ctrl.GetWindowSize(5, 1.0)
	if s5 != 55 {
		t.Errorf("Expected size 55 at gen 5, got %d", s5)
	}

	// Gen 10: 100% progress -> end size (100)
	s10 := ctrl.GetWindowSize(10, 1.0)
	if s10 != 100 {
		t.Errorf("Expected size 100 at gen 10, got %d", s10)
	}

	// Gen 15: >100% progress -> clamped to end size (100)
	s15 := ctrl.GetWindowSize(15, 1.0)
	if s15 != 100 {
		t.Errorf("Expected size 100 at gen 15, got %d", s15)
	}
}

func TestDiversityFeedbackWindowController(t *testing.T) {
	// MinSize=10, MaxSize=100, Target=0.5, Sensitivity=10.0
	ctrl := NewDiversityFeedbackWindowController[any, struct{}](10, 100, 0.5, 10.0)

	// High diversity (>0.5) -> smaller window size
	sHigh := ctrl.GetWindowSize(0, 0.9)
	// Low diversity (<0.5) -> larger window size
	sLow := ctrl.GetWindowSize(0, 0.1)

	if sHigh >= sLow {
		t.Errorf("Expected high diversity window size (%d) to be smaller than low diversity window size (%d)", sHigh, sLow)
	}
}

func TestCallbackWindowController(t *testing.T) {
	called := false
	ctrl := NewCallbackWindowController[any, struct{}](func(gen int, div float64) int {
		called = true
		return 42
	})

	size := ctrl.GetWindowSize(5, 0.5)
	if size != 42 || !called {
		t.Errorf("Expected size 42 and callback to be executed, got size %d, callback called: %v", size, called)
	}
}

func TestEngine_AdaptiveWindowIntegration(t *testing.T) {
	def := NewDefinition[*TestWindowEnv, struct{}]()
	l1 := def.AddLocus("L1", LocusBehavioral)
	l1.AddGene("G1", func(ctx Context[*TestWindowEnv, struct{}]) {})

	testEnv := &TestWindowEnv{}

	config := EngineConfig[*TestWindowEnv, struct{}]{
		PopulationSize:     4,
		MaxGenerations:     5,
		AdaptiveWindow:     true,
		MinWindowSize:      10,
		MaxWindowSize:      100,
		WindowController:   NewLinearDecayWindowController[*TestWindowEnv, struct{}](10, 100, 5),
		Env:                testEnv,
		FitnessFunc: func(g Genome, env *TestWindowEnv) []float64 {
			// Check that env.windowSize has been set to the active window size during evaluation
			if env.windowSize < 10 || env.windowSize > 100 {
				panic("Environment window size out of bounds")
			}
			return []float64{float64(env.windowSize)}
		},
		Selector:     GenericTournamentSelector[*TestWindowEnv, struct{}]{Size: 2},
		Crossoverers: []WeightedCrossoverer{{Crossoverer: SinglePointCrossover{}}},
		Mutators:     []WeightedMutator{{Mutator: CategoricalMutator{Probability: 0.0}}},
		Silent:       true,
	}

	engine, err := NewEngine[*TestWindowEnv, struct{}](config)
	if err != nil {
		t.Fatalf("Failed to create engine: %v", err)
	}

	// Run evolution
	_, err = engine.Run(def)
	if err != nil {
		t.Fatalf("Failed to run engine: %v", err)
	}

	// At the end (Gen 5 / 100% progress), env.windowSize should be 100
	if testEnv.windowSize != 100 {
		t.Errorf("Expected env window size to reach 100 at end of evolution, got %d", testEnv.windowSize)
	}
}
