package nucleotide

import (
	"math"
)

// AdaptiveWindowController defines the interface for dynamically adjusting evaluation window size.
type AdaptiveWindowController[Env any, State any] interface {
	// GetWindowSize returns the number of active training scenarios/samples to evaluate for the current generation.
	GetWindowSize(generation int, diversity float64) int
}

// WindowAwareEnvironment allows Env implementations to dynamically receive the active evaluation window size.
type WindowAwareEnvironment interface {
	SetWindowSize(size int)
}

// LinearDecayWindowController decays (or grows) the window size linearly based on the generation progress.
type LinearDecayWindowController[Env any, State any] struct {
	StartSize      int
	EndSize        int
	MaxGenerations int
}

// NewLinearDecayWindowController creates a new LinearDecayWindowController.
func NewLinearDecayWindowController[Env any, State any](start, end, maxGens int) *LinearDecayWindowController[Env, State] {
	if maxGens <= 0 {
		maxGens = 100
	}
	return &LinearDecayWindowController[Env, State]{
		StartSize:      start,
		EndSize:        end,
		MaxGenerations: maxGens,
	}
}

// GetWindowSize calculates the window size using linear interpolation.
func (c *LinearDecayWindowController[Env, State]) GetWindowSize(generation int, diversity float64) int {
	progress := float64(generation) / float64(c.MaxGenerations)
	if progress > 1.0 {
		progress = 1.0
	}
	return c.StartSize + int(progress*float64(c.EndSize-c.StartSize))
}

// DiversityFeedbackWindowController adjusts the window size based on diversity.
// If diversity is low, it increases the window size to force generalization.
// If diversity is high, it decreases the window size to speed up convergence.
type DiversityFeedbackWindowController[Env any, State any] struct {
	MinSize         int
	MaxSize         int
	TargetDiversity float64
	Sensitivity     float64
}

// NewDiversityFeedbackWindowController creates a new DiversityFeedbackWindowController.
func NewDiversityFeedbackWindowController[Env any, State any](min, max int, target float64, sensitivity float64) *DiversityFeedbackWindowController[Env, State] {
	if sensitivity == 0 {
		sensitivity = 10.0
	}
	if min <= 0 {
		min = 10
	}
	if max <= 0 {
		max = 100
	}
	return &DiversityFeedbackWindowController[Env, State]{
		MinSize:         min,
		MaxSize:         max,
		TargetDiversity: target,
		Sensitivity:     sensitivity,
	}
}

// GetWindowSize calculates the window size using a sigmoid curve.
func (c *DiversityFeedbackWindowController[Env, State]) GetWindowSize(generation int, diversity float64) int {
	exponent := c.Sensitivity * (diversity - c.TargetDiversity)
	scaler := 1.0 / (1.0 + math.Exp(exponent))
	return c.MinSize + int(scaler*float64(c.MaxSize-c.MinSize))
}

// CallbackWindowController delegates the window size calculation to a custom user-defined function.
type CallbackWindowController[Env any, State any] struct {
	Callback func(generation int, diversity float64) int
}

// NewCallbackWindowController creates a new CallbackWindowController.
func NewCallbackWindowController[Env any, State any](cb func(generation int, diversity float64) int) *CallbackWindowController[Env, State] {
	return &CallbackWindowController[Env, State]{
		Callback: cb,
	}
}

// GetWindowSize calls the custom callback.
func (c *CallbackWindowController[Env, State]) GetWindowSize(generation int, diversity float64) int {
	if c.Callback == nil {
		return 0
	}
	return c.Callback(generation, diversity)
}
