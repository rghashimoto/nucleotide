package main

import (
	"fmt"
	"math"
	"math/rand"
	"time"

	"github.com/rghashimoto/nucleotide"
)

type DataPoint struct {
	X float64
	Y float64
}

type RegressionEnv struct {
	Dataset []DataPoint
}

func main() {
	rand.Seed(time.Now().UnixNano())

	// Generate target dataset based on: y = x^2 - x + 2
	dataset := make([]DataPoint, 21)
	for i := 0; i <= 20; i++ {
		x := -2.0 + float64(i)*0.2 // x in [-2.0, 2.0]
		y := x*x - x + 2.0
		dataset[i] = DataPoint{X: x, Y: y}
	}
	env := RegressionEnv{Dataset: dataset}

	// GP Configuration
	gpConfig := &nucleotide.GPConfig{
		Functions: nucleotide.GetBasicArithmeticFunctions(),
		Variables: []string{"x"},
		Constants: []float64{1.0, 2.0, 3.0},
		MinDepth:  2,
		MaxDepth:  4,
	}

	// Definition mapping (empty since pop is customized)
	def := nucleotide.NewDefinition[RegressionEnv, struct{}]()

	// Fitness evaluation: mean squared error
	fitnessFunc := func(g nucleotide.Genome, e RegressionEnv) []float64 {
		gpGen := g.(*nucleotide.GPGenome)
		mse := 0.0
		for _, dp := range e.Dataset {
			vars := map[string]float64{"x": dp.X}
			pred := gpGen.Evaluate(vars)
			diff := pred - dp.Y
			mse += diff * diff
		}
		mse /= float64(len(e.Dataset))

		// Convert MSE to a fitness value to maximize (where MSE -> 0 yields 1000.0)
		fitness := 1000.0 / (1.0 + mse)
		return []float64{fitness}
	}

	// Create Engine Config
	config := nucleotide.EngineConfig[RegressionEnv, struct{}]{
		PopulationSize: 100,
		MaxGenerations: 40,
		FitnessFunc:    fitnessFunc,
		Selector:       nucleotide.GenericTournamentSelector[RegressionEnv, struct{}]{Size: 5},
		Crossoverers:   []nucleotide.WeightedCrossoverer{{Crossoverer: nucleotide.GPCrossover{MaxDepth: 6}, Weight: 0.8}},
		Mutators:       []nucleotide.WeightedMutator{{Mutator: nucleotide.GPMutator{Config: gpConfig, SubtreeProb: 0.5, MaxDepth: 6, Probability: 1.0}, Weight: 0.2}},
		Elitism:        2,
		Env:            env,
		Strategy:       &nucleotide.StandardGeneration[RegressionEnv, struct{}]{},
		PopulationFunc: func(d *nucleotide.Definition[RegressionEnv, struct{}], size int) nucleotide.Population[RegressionEnv, struct{}] {
			genomes := nucleotide.NewRampedHalfAndHalfPopulation(gpConfig, size)
			pop := make(nucleotide.Population[RegressionEnv, struct{}], size)
			for i, g := range genomes {
				pop[i] = &nucleotide.Individual[RegressionEnv, struct{}]{
					Genome: g,
				}
			}
			return pop
		},
	}

	engine, err := nucleotide.NewEngine(config)
	if err != nil {
		panic(err)
	}

	fmt.Println("Starting symbolic regression evolution to discover: y = x^2 - x + 2 ...")
	bestInd, err := engine.Run(def)
	if err != nil {
		panic(err)
	}

	bestGP := bestInd.Genome.(*nucleotide.GPGenome)
	fmt.Printf("\nEvolved Best Equation: y = %s\n", bestGP.String())
	
	// Print sample predictions compared to actual targets
	fmt.Println("\nComparison of Evolved Model vs Target:")
	fmt.Printf("%6s | %10s | %10s | %10s\n", "X", "Actual Y", "Predicted Y", "Error")
	fmt.Println("-------------------------------------------------")
	for i := 0; i <= 10; i++ {
		x := -2.0 + float64(i)*0.4
		y := x*x - x + 2.0
		pred := bestGP.Evaluate(map[string]float64{"x": x})
		fmt.Printf("%6.2f | %10.4f | %10.4f | %10.4f\n", x, y, pred, math.Abs(pred-y))
	}
}
