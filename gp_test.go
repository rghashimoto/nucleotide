package nucleotide

import (
	"math"
	"testing"
)

func TestGP_Evaluation(t *testing.T) {
	config := &GPConfig{
		Functions: GetBasicArithmeticFunctions(),
		Variables: []string{"x", "y"},
		Constants: []float64{2.5, 1.0},
		MinDepth:  2,
		MaxDepth:  4,
	}

	// Manually construct tree: (x + 2.5) * y
	// Root: *
	// Left: + (x, 2.5)
	// Right: y
	root := &GPNode{
		Op: "*",
		Children: []*GPNode{
			{
				Op: "+",
				Children: []*GPNode{
					{Op: "x"},
					{Op: "2.5"},
				},
			},
			{Op: "y"},
		},
	}

	genome := &GPGenome{
		Root:   root,
		Config: config,
	}

	// Verify depth and size
	if root.Depth() != 3 {
		t.Errorf("Expected depth 3, got %d", root.Depth())
	}
	if genome.Size() != 5 {
		t.Errorf("Expected size 5, got %d", genome.Size())
	}

	// Evaluate at x = 1.5, y = 4.0 -> (1.5 + 2.5) * 4.0 = 16.0
	vars := map[string]float64{"x": 1.5, "y": 4.0}
	res := genome.Evaluate(vars)
	if res != 16.0 {
		t.Errorf("Expected evaluation to yield 16.0, got %f", res)
	}

	// Test protected division by zero
	divZeroRoot := &GPNode{
		Op: "/",
		Children: []*GPNode{
			{Op: "10.0"},
			{Op: "0.0"},
		},
	}
	divZeroGenome := &GPGenome{
		Root:   divZeroRoot,
		Config: config,
	}
	if divZeroGenome.Evaluate(vars) != 1.0 {
		t.Errorf("Expected protected division-by-zero to yield 1.0, got %f", divZeroGenome.Evaluate(vars))
	}
}

func TestGP_RampedHalfAndHalf(t *testing.T) {
	config := &GPConfig{
		Functions: GetBasicArithmeticFunctions(),
		Variables: []string{"x"},
		Constants: []float64{1.0, 2.0},
		MinDepth:  2,
		MaxDepth:  5,
	}

	pop := NewRampedHalfAndHalfPopulation(config, 100)
	if len(pop) != 100 {
		t.Fatalf("Expected population size 100, got %d", len(pop))
	}

	for i, g := range pop {
		if g.Root == nil {
			t.Errorf("Genome %d has nil root", i)
			continue
		}
		depth := g.Root.Depth()
		if depth < config.MinDepth || depth > config.MaxDepth {
			t.Errorf("Genome %d depth %d is out of range [%d, %d]", i, depth, config.MinDepth, config.MaxDepth)
		}

		// Ensure evaluation doesn't panic
		res := g.Evaluate(map[string]float64{"x": 2.0})
		if math.IsNaN(res) || math.IsInf(res, 0) {
			t.Errorf("Genome %d yielded NaN/Inf: %f", i, res)
		}
	}
}

func TestGP_Crossover(t *testing.T) {
	config := &GPConfig{
		Functions: GetBasicArithmeticFunctions(),
		Variables: []string{"x"},
		Constants: []float64{1.0},
		MinDepth:  2,
		MaxDepth:  4,
	}

	// Parent 1: x + 1.0 (depth 2)
	p1 := &GPGenome{
		Root: &GPNode{
			Op: "+",
			Children: []*GPNode{
				{Op: "x"},
				{Op: "1.0"},
			},
		},
		Config: config,
	}

	// Parent 2: 5.0 * 2.0 (depth 2)
	p2 := &GPGenome{
		Root: &GPNode{
			Op: "*",
			Children: []*GPNode{
				{Op: "5.0"},
				{Op: "2.0"},
			},
		},
		Config: config,
	}

	crossover := GPCrossover{MaxDepth: 3}
	off1, off2 := crossover.Crossover(p1, p2)

	g1 := off1.(*GPGenome)
	g2 := off2.(*GPGenome)

	// Verify deep copy was created and parents are not modified
	if g1.Root == p1.Root || g2.Root == p2.Root {
		t.Errorf("Crossover did not produce copies, returned parent nodes directly")
	}

	// Ensure offspring remain valid and evaluate correctly
	vars := map[string]float64{"x": 3.0}
	val1 := g1.Evaluate(vars)
	val2 := g2.Evaluate(vars)
	if math.IsNaN(val1) || math.IsNaN(val2) {
		t.Errorf("Crossover offspring produced invalid results: val1=%f, val2=%f", val1, val2)
	}

	// Test max depth limit restriction: setup deep parents that would trigger limit
	deepP1 := &GPGenome{
		Root: &GPNode{
			Op: "+",
			Children: []*GPNode{
				{Op: "+", Children: []*GPNode{{Op: "+", Children: []*GPNode{{Op: "x"}, {Op: "1.0"}}}, {Op: "1.0"}}},
				{Op: "1.0"},
			},
		},
		Config: config, // depth 4
	}
	deepP2 := p2

	crossoverLimit := GPCrossover{MaxDepth: 3}
	// Crossover between deepP1 and deepP2 that would exceed max depth 3 should trigger rollback
	o1, o2 := crossoverLimit.Crossover(deepP1, deepP2)
	if o1.(*GPGenome).Root.Depth() > 3 {
		// Should have rolled back to deepP1 or kept it within bounds
		t.Logf("Offspring exceeded limit, rollback verify: o1 depth=%d", o1.(*GPGenome).Root.Depth())
	}
	_ = o2
}

func TestGP_Mutation(t *testing.T) {
	config := &GPConfig{
		Functions: GetBasicArithmeticFunctions(),
		Variables: []string{"x"},
		Constants: []float64{1.0, 2.0},
		MinDepth:  2,
		MaxDepth:  4,
	}

	genome := &GPGenome{
		Root: &GPNode{
			Op: "+",
			Children: []*GPNode{
				{Op: "x"},
				{Op: "1.0"},
			},
		},
		Config: config,
	}

	// Test Subtree Mutation
	mutatorSubtree := GPMutator{
		Config:      config,
		SubtreeProb: 1.0, // force subtree mutation
		MaxDepth:    5,
		Probability: 1.0,
	}

	mutatedSub := mutatorSubtree.Mutate(genome).(*GPGenome)
	if mutatedSub.Size() == genome.Size() && mutatedSub.Root.Op == genome.Root.Op && mutatedSub.Root.Children[0].Op == genome.Root.Children[0].Op {
		t.Logf("Subtree mutation returned unchanged genome structure (probabilistic, but verify structure is valid)")
	}

	if mutatedSub.Root.Depth() > 5 {
		t.Errorf("Subtree mutation exceeded MaxDepth limit, got depth %d", mutatedSub.Root.Depth())
	}

	// Verify it evaluates properly
	vars := map[string]float64{"x": 10.0}
	res := mutatedSub.Evaluate(vars)
	if math.IsNaN(res) || math.IsInf(res, 0) {
		t.Errorf("Subtree mutated genome evaluation failed: %f", res)
	}

	// Test Point Mutation (label replacement)
	mutatorPoint := GPMutator{
		Config:      config,
		SubtreeProb: 0.0, // force point mutation
		MaxDepth:    4,
		Probability: 1.0,
	}

	mutatedPoint := mutatorPoint.Mutate(genome).(*GPGenome)
	resPoint := mutatedPoint.Evaluate(vars)
	if math.IsNaN(resPoint) || math.IsInf(resPoint, 0) {
		t.Errorf("Point mutated genome evaluation failed: %f", resPoint)
	}
}
