package nucleotide

import (
	"math"
)

// AdaptivePopulationController defines the interface for dynamically adjusting population sizes.
type AdaptivePopulationController[Env any, State any] interface {
	// GetPopulationSize returns the new target population size.
	GetPopulationSize(e *Engine[Env, State]) int
}

// DiversitySigmoidPopulationController implements a dynamic population size adjustment
// based on a sigmoid function of genotypic diversity.
// If diversity is low, it increases population size to search more space.
// If diversity is high, it decreases population size to optimize resource usage.
type DiversitySigmoidPopulationController[Env any, State any] struct {
	TargetDiversity float64 // The desired diversity level (e.g., 0.3)
	Sensitivity     float64 // Controls the steepness of the adjustment curve (e.g., 10.0)
	BaseSize        int     // The baseline population size (around TargetDiversity)
	MinSize         int     // The minimum size this controller will suggest
	MaxSize         int     // The maximum size this controller will suggest
}

// NewDiversitySigmoidPopulationController creates a new DiversitySigmoidPopulationController.
func NewDiversitySigmoidPopulationController[Env any, State any](target float64, sensitivity float64, base, min, max int) *DiversitySigmoidPopulationController[Env, State] {
	if sensitivity == 0 {
		sensitivity = 10.0
	}
	if base <= 0 {
		base = 100
	}
	if min <= 0 {
		min = 10
	}
	if max <= 0 {
		max = 1000
	}
	return &DiversitySigmoidPopulationController[Env, State]{
		TargetDiversity: target,
		Sensitivity:     sensitivity,
		BaseSize:        base,
		MinSize:         min,
		MaxSize:         max,
	}
}

// GetPopulationSize computes target population size based on current genotypic diversity.
func (c *DiversitySigmoidPopulationController[Env, State]) GetPopulationSize(e *Engine[Env, State]) int {
	div := e.genotypicDiversity()
	exponent := c.Sensitivity * (div - c.TargetDiversity)
	// If diversity is low, exponent is negative, so Exp(exponent) is close to 0, meaning
	// 1 / (1 + Exp) is close to 1, returning size near MaxSize.
	// If diversity is high, exponent is positive, Exp(exponent) is large, meaning
	// 1 / (1 + Exp) is close to 0, returning size near MinSize.
	scaler := 1.0 / (1.0 + math.Exp(exponent))
	size := c.MinSize + int(scaler*float64(c.MaxSize-c.MinSize))
	return size
}

// DiversityThresholdPopulationController adjusts population size based on simple thresholds.
// If diversity falls below LowThreshold, it increases population size by IncreaseFactor.
// If diversity goes above HighThreshold, it decreases population size by DecreaseFactor.
type DiversityThresholdPopulationController[Env any, State any] struct {
	LowThreshold   float64
	HighThreshold  float64
	IncreaseFactor float64
	DecreaseFactor float64
	BaselineSize   int
}

// NewDiversityThresholdPopulationController creates a new DiversityThresholdPopulationController.
func NewDiversityThresholdPopulationController[Env any, State any](low, high, inc, dec float64, baseline int) *DiversityThresholdPopulationController[Env, State] {
	if inc <= 1.0 {
		inc = 1.2
	}
	if dec <= 0.0 || dec >= 1.0 {
		dec = 0.8
	}
	if baseline <= 0 {
		baseline = 100
	}
	return &DiversityThresholdPopulationController[Env, State]{
		LowThreshold:   low,
		HighThreshold:  high,
		IncreaseFactor: inc,
		DecreaseFactor: dec,
		BaselineSize:   baseline,
	}
}

// GetPopulationSize adjusts population size step-wise.
func (c *DiversityThresholdPopulationController[Env, State]) GetPopulationSize(e *Engine[Env, State]) int {
	div := e.genotypicDiversity()
	currentSize := e.Config.PopulationSize
	if currentSize <= 0 {
		currentSize = c.BaselineSize
	}

	if div < c.LowThreshold {
		return int(float64(currentSize) * c.IncreaseFactor)
	} else if div > c.HighThreshold {
		newSize := int(float64(currentSize) * c.DecreaseFactor)
		if newSize < c.BaselineSize {
			return c.BaselineSize
		}
		return newSize
	}
	return currentSize
}

// StagnationPopulationController adjusts population size based on fitness stagnation.
// If the best fitness has not improved for StagnationLimit generations, it increases the size.
// Once it starts improving, it decays or resets the size.
type StagnationPopulationController[Env any, State any] struct {
	StagnationLimit int
	IncreaseFactor  float64
	DecreaseFactor  float64
	BaselineSize    int

	// Internal state
	lastBestFitness float64
	stagnationCount int
	currentSize     int
	initialized     bool
}

// NewStagnationPopulationController creates a new StagnationPopulationController.
func NewStagnationPopulationController[Env any, State any](limit int, inc, dec float64, baseline int) *StagnationPopulationController[Env, State] {
	if limit <= 0 {
		limit = 5
	}
	if inc <= 1.0 {
		inc = 1.25
	}
	if dec < 0.0 || dec > 1.0 {
		dec = 0.0 // 0 means instant reset to baseline
	}
	if baseline <= 0 {
		baseline = 100
	}
	return &StagnationPopulationController[Env, State]{
		StagnationLimit: limit,
		IncreaseFactor:  inc,
		DecreaseFactor:  dec,
		BaselineSize:    baseline,
		currentSize:     baseline,
	}
}

// GetPopulationSize evaluates stagnation and scales size if needed.
func (c *StagnationPopulationController[Env, State]) GetPopulationSize(e *Engine[Env, State]) int {
	best := e.Population.Best()
	if best == nil || len(best.Fitness) == 0 {
		return c.currentSize
	}

	currentFitness := best.Fitness[0]

	if !c.initialized {
		c.lastBestFitness = currentFitness
		c.currentSize = e.Config.PopulationSize
		if c.currentSize <= 0 {
			c.currentSize = c.BaselineSize
		}
		c.initialized = true
		return c.currentSize
	}

	isMinimizing := len(e.Config.ObjectiveDirections) > 0 && e.Config.ObjectiveDirections[0] == Minimize
	improved := false
	if isMinimizing {
		improved = currentFitness < c.lastBestFitness
	} else {
		improved = currentFitness > c.lastBestFitness
	}

	if improved {
		c.lastBestFitness = currentFitness
		c.stagnationCount = 0
		if c.DecreaseFactor > 0 {
			c.currentSize = int(float64(c.currentSize) * c.DecreaseFactor)
			if c.currentSize < c.BaselineSize {
				c.currentSize = c.BaselineSize
			}
		} else {
			c.currentSize = c.BaselineSize
		}
	} else {
		c.stagnationCount++
		if c.stagnationCount >= c.StagnationLimit {
			c.currentSize = int(float64(c.currentSize) * c.IncreaseFactor)
			c.stagnationCount = 0
		}
	}

	return c.currentSize
}

// PopulationScheduleType defines scheduling methods for population sizing.
type PopulationScheduleType int

const (
	PopulationScheduleLinear PopulationScheduleType = iota
	PopulationScheduleExponential
	PopulationScheduleCosine
)

// TemporalSchedulePopulationController scales population size based on progress towards MaxGenerations.
type TemporalSchedulePopulationController[Env any, State any] struct {
	Type        PopulationScheduleType
	InitialSize int
	TargetSize  int
	CycleLength int
}

// NewTemporalSchedulePopulationController creates a new TemporalSchedulePopulationController.
func NewTemporalSchedulePopulationController[Env any, State any](sType PopulationScheduleType, initSize, targetSize, cycle int) *TemporalSchedulePopulationController[Env, State] {
	if initSize <= 0 {
		initSize = 100
	}
	if targetSize <= 0 {
		targetSize = 100
	}
	return &TemporalSchedulePopulationController[Env, State]{
		Type:        sType,
		InitialSize: initSize,
		TargetSize:  targetSize,
		CycleLength: cycle,
	}
}

// GetPopulationSize returns the scheduled population size for the current generation.
func (c *TemporalSchedulePopulationController[Env, State]) GetPopulationSize(e *Engine[Env, State]) int {
	maxGens := e.Config.MaxGenerations
	if maxGens <= 0 {
		maxGens = 100
	}
	currentGen := e.Generation

	progress := float64(currentGen) / float64(maxGens)
	if progress > 1.0 {
		progress = 1.0
	}

	switch c.Type {
	case PopulationScheduleLinear:
		return c.InitialSize + int(progress*float64(c.TargetSize-c.InitialSize))

	case PopulationScheduleExponential:
		if c.InitialSize == 0 {
			c.InitialSize = 1
		}
		ratio := float64(c.TargetSize) / float64(c.InitialSize)
		return int(float64(c.InitialSize) * math.Pow(ratio, progress))

	case PopulationScheduleCosine:
		cycleLen := c.CycleLength
		if cycleLen <= 0 {
			cycleLen = 10
		}
		denom := cycleLen
		if cycleLen > 1 {
			denom = cycleLen - 1
		}
		cycleGen := currentGen % cycleLen
		cosProgress := math.Cos(math.Pi * float64(cycleGen) / float64(denom))
		return c.TargetSize + int(0.5*float64(c.InitialSize-c.TargetSize)*(1.0+cosProgress))

	default:
		return e.Config.PopulationSize
	}
}

// CallbackPopulationController adjusts population size via a user-defined function.
type CallbackPopulationController[Env any, State any] struct {
	Callback func(e *Engine[Env, State]) int
}

// NewCallbackPopulationController creates a new CallbackPopulationController.
func NewCallbackPopulationController[Env any, State any](cb func(e *Engine[Env, State]) int) *CallbackPopulationController[Env, State] {
	return &CallbackPopulationController[Env, State]{
		Callback: cb,
	}
}

// GetPopulationSize delegates the size computation to the user-supplied callback.
func (c *CallbackPopulationController[Env, State]) GetPopulationSize(e *Engine[Env, State]) int {
	if c.Callback == nil {
		return e.Config.PopulationSize
	}
	return c.Callback(e)
}
