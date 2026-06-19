package nucleotide

import (
	"math"
	"math/rand"
	"strconv"
)

// GPFunction represents the evaluation signature of a tree function node.
type GPFunction func(args []float64) float64

// GPFunctionInfo contains metadata and evaluation callback for a tree function.
type GPFunctionInfo struct {
	Name  string
	Arity int
	Eval  GPFunction
}

// GPConfig groups all settings, terminals, functions, and limits for tree GP.
type GPConfig struct {
	Functions []GPFunctionInfo
	Variables []string
	Constants []float64
	MinDepth  int
	MaxDepth  int
}

// GPNode represents a single function, variable, or constant node in a GP syntax tree.
type GPNode struct {
	Op       string
	Children []*GPNode
}

// GPGenome wraps a GP syntax tree and implements the Genome interface.
type GPGenome struct {
	Root   *GPNode
	Config *GPConfig
}

// Size returns the total number of nodes in the syntax tree.
func (g *GPGenome) Size() int {
	return g.Root.Size()
}

// Size returns the number of nodes under this node recursively.
func (n *GPNode) Size() int {
	if n == nil {
		return 0
	}
	sz := 1
	for _, child := range n.Children {
		sz += child.Size()
	}
	return sz
}

// Depth returns the maximum depth of the syntax tree under this node (1-indexed).
func (n *GPNode) Depth() int {
	if n == nil {
		return 0
	}
	maxChildDepth := 0
	for _, child := range n.Children {
		d := child.Depth()
		if d > maxChildDepth {
			maxChildDepth = d
		}
	}
	return 1 + maxChildDepth
}

// Copy returns a deep copy of the GPNode syntax tree.
func (n *GPNode) Copy() *GPNode {
	if n == nil {
		return nil
	}
	cp := &GPNode{
		Op:       n.Op,
		Children: make([]*GPNode, len(n.Children)),
	}
	for i, child := range n.Children {
		cp.Children[i] = child.Copy()
	}
	return cp
}

// Copy returns a deep copy of the GPGenome.
func (g *GPGenome) Copy() Genome {
	return &GPGenome{
		Root:   g.Root.Copy(),
		Config: g.Config,
	}
}

// Evaluate recursively evaluates the syntax tree value using the provided variable mapping.
func (g *GPGenome) Evaluate(vars map[string]float64) float64 {
	return g.Root.Evaluate(vars, g.Config)
}

// Evaluate recursively computes the subtree value.
func (n *GPNode) Evaluate(vars map[string]float64, config *GPConfig) float64 {
	if n == nil {
		return 0.0
	}

	// 1. Check if Op is a variable
	for _, v := range config.Variables {
		if n.Op == v {
			return vars[v]
		}
	}

	// 2. Check if Op is a registered function
	for _, f := range config.Functions {
		if n.Op == f.Name {
			args := make([]float64, len(n.Children))
			for i, child := range n.Children {
				args[i] = child.Evaluate(vars, config)
			}
			return f.Eval(args)
		}
	}

	// 3. Fallback to parse Op as a constant value
	val, err := strconv.ParseFloat(n.Op, 64)
	if err != nil {
		return 0.0
	}
	return val
}

// GetBasicArithmeticFunctions returns standard +, -, *, and protected / operators.
func GetBasicArithmeticFunctions() []GPFunctionInfo {
	return []GPFunctionInfo{
		{
			Name:  "+",
			Arity: 2,
			Eval: func(args []float64) float64 {
				return args[0] + args[1]
			},
		},
		{
			Name:  "-",
			Arity: 2,
			Eval: func(args []float64) float64 {
				return args[0] - args[1]
			},
		},
		{
			Name:  "*",
			Arity: 2,
			Eval: func(args []float64) float64 {
				return args[0] * args[1]
			},
		},
		{
			Name:  "/",
			Arity: 2,
			Eval: func(args []float64) float64 {
				if args[1] == 0.0 {
					return 1.0 // Protected division
				}
				return args[0] / args[1]
			},
		},
	}
}

// GetAdvancedFunctions returns sin, cos, protected exp, and protected log operators.
func GetAdvancedFunctions() []GPFunctionInfo {
	return []GPFunctionInfo{
		{
			Name:  "sin",
			Arity: 1,
			Eval: func(args []float64) float64 {
				return math.Sin(args[0])
			},
		},
		{
			Name:  "cos",
			Arity: 1,
			Eval: func(args []float64) float64 {
				return math.Cos(args[0])
			},
		},
		{
			Name:  "exp",
			Arity: 1,
			Eval: func(args []float64) float64 {
				val := math.Exp(args[0])
				if math.IsNaN(val) || math.IsInf(val, 0) {
					return 1.0 // Protected exponential
				}
				return val
			},
		},
		{
			Name:  "log",
			Arity: 1,
			Eval: func(args []float64) float64 {
				if args[0] <= 0.0 {
					return 1.0 // Protected log
				}
				return math.Log(args[0])
			},
		},
	}
}

// generateTree recursively generates a random tree node.
func generateTree(config *GPConfig, depth int, maxDepth int, full bool) *GPNode {
	totalTerminals := len(config.Variables) + len(config.Constants)
	totalFunctions := len(config.Functions)

	// Determine if we must choose a terminal node
	chooseTerminal := false
	if depth >= maxDepth {
		chooseTerminal = true
	} else if depth >= config.MinDepth && !full {
		// Probabilistic choice between function and terminal
		prob := float64(totalTerminals) / float64(totalTerminals+totalFunctions)
		if rand.Float64() < prob {
			chooseTerminal = true
		}
	}

	if chooseTerminal && totalTerminals > 0 {
		// Pick terminal (variable or constant)
		varOp := ""
		if len(config.Variables) > 0 && (len(config.Constants) == 0 || rand.Float64() < float64(len(config.Variables))/float64(totalTerminals)) {
			varOp = config.Variables[rand.Intn(len(config.Variables))]
		} else if len(config.Constants) > 0 {
			varOp = strconv.FormatFloat(config.Constants[rand.Intn(len(config.Constants))], 'f', -1, 64)
		} else {
			varOp = "1.0"
		}
		return &GPNode{Op: varOp}
	}

	// Pick a function node
	if totalFunctions == 0 {
		return &GPNode{Op: "1.0"}
	}

	fn := config.Functions[rand.Intn(totalFunctions)]
	n := &GPNode{
		Op:       fn.Name,
		Children: make([]*GPNode, fn.Arity),
	}

	for i := 0; i < fn.Arity; i++ {
		n.Children[i] = generateTree(config, depth+1, maxDepth, full)
	}

	return n
}

// NewRampedHalfAndHalfPopulation generates a diverse population of GPGenomes using ramped half-and-half.
func NewRampedHalfAndHalfPopulation(config *GPConfig, size int) []*GPGenome {
	pop := make([]*GPGenome, size)
	depthRange := config.MaxDepth - config.MinDepth + 1
	if depthRange <= 0 {
		depthRange = 1
	}

	for i := 0; i < size; i++ {
		// Vary maximum depth from MinDepth to MaxDepth across the population
		depth := config.MinDepth + (i % depthRange)
		// Alternate between Full and Grow methods
		full := (i/depthRange)%2 == 0
		pop[i] = &GPGenome{
			Root:   generateTree(config, 1, depth, full),
			Config: config,
		}
	}
	return pop
}

type gpNodeRef struct {
	node     *GPNode
	parent   *GPNode
	childIdx int
}

func collectGPNodeRefs(n *GPNode, parent *GPNode, childIdx int, refs *[]gpNodeRef) {
	if n == nil {
		return
	}
	*refs = append(*refs, gpNodeRef{node: n, parent: parent, childIdx: childIdx})
	for i, child := range n.Children {
		collectGPNodeRefs(child, n, i, refs)
	}
}

// GPCrossover performs standard subtree crossover on GPGenomes with max depth protection.
type GPCrossover struct {
	MaxDepth int // Hard limit to combat tree bloat (defaults to 10 if <= 0)
}

// Crossover exchanges subtrees between two GPGenomes.
func (c GPCrossover) Crossover(p1, p2 Genome) (Genome, Genome) {
	gp1, ok1 := p1.(*GPGenome)
	gp2, ok2 := p2.(*GPGenome)
	if !ok1 || !ok2 {
		return p1.Copy(), p2.Copy()
	}

	c1 := gp1.Copy().(*GPGenome)
	c2 := gp2.Copy().(*GPGenome)

	var refs1, refs2 []gpNodeRef
	collectGPNodeRefs(c1.Root, nil, -1, &refs1)
	collectGPNodeRefs(c2.Root, nil, -1, &refs2)

	if len(refs1) == 0 || len(refs2) == 0 {
		return c1, c2
	}

	pt1 := refs1[rand.Intn(len(refs1))]
	pt2 := refs2[rand.Intn(len(refs2))]

	// Swap subtrees
	if pt1.parent == nil {
		c1.Root = pt2.node.Copy()
	} else {
		pt1.parent.Children[pt1.childIdx] = pt2.node.Copy()
	}

	if pt2.parent == nil {
		c2.Root = pt1.node.Copy()
	} else {
		pt2.parent.Children[pt2.childIdx] = pt1.node.Copy()
	}

	// Depth protection
	limit := c.MaxDepth
	if limit <= 0 {
		limit = 10
	}

	if c1.Root.Depth() > limit {
		c1 = gp1.Copy().(*GPGenome) // rollback
	}
	if c2.Root.Depth() > limit {
		c2 = gp2.Copy().(*GPGenome) // rollback
	}

	return c1, c2
}

// GPMutator performs point or subtree mutation on GPGenomes.
type GPMutator struct {
	Config      *GPConfig
	SubtreeProb float64 // Probability of subtree mutation vs point mutation
	MaxDepth    int     // Hard limit to combat tree bloat (defaults to 10 if <= 0)
	Probability float64 // Probability of mutation occurring on the genome
}

// Mutate modifies a GPGenome tree structure.
func (m GPMutator) Mutate(g Genome) Genome {
	gp, ok := g.(*GPGenome)
	if !ok {
		return g.Copy()
	}

	mutated := gp.Copy().(*GPGenome)
	if rand.Float64() > m.Probability {
		return mutated
	}

	var refs []gpNodeRef
	collectGPNodeRefs(mutated.Root, nil, -1, &refs)
	if len(refs) == 0 {
		return mutated
	}

	pt := refs[rand.Intn(len(refs))]

	if rand.Float64() < m.SubtreeProb {
		// Subtree Mutation: replace with a new random subtree of depth 1 to 3
		newSubtree := generateTree(mutated.Config, 1, rand.Intn(3)+1, false)
		if pt.parent == nil {
			mutated.Root = newSubtree
		} else {
			pt.parent.Children[pt.childIdx] = newSubtree
		}
	} else {
		// Point Mutation: replace node label
		isVar := false
		for _, v := range mutated.Config.Variables {
			if pt.node.Op == v {
				isVar = true
				break
			}
		}

		if isVar {
			// Replace with random variable or constant
			totalTerminals := len(mutated.Config.Variables) + len(mutated.Config.Constants)
			if totalTerminals > 0 {
				if len(mutated.Config.Variables) > 0 && (len(mutated.Config.Constants) == 0 || rand.Float64() < float64(len(mutated.Config.Variables))/float64(totalTerminals)) {
					pt.node.Op = mutated.Config.Variables[rand.Intn(len(mutated.Config.Variables))]
				} else if len(mutated.Config.Constants) > 0 {
					pt.node.Op = strconv.FormatFloat(mutated.Config.Constants[rand.Intn(len(mutated.Config.Constants))], 'f', -1, 64)
				}
			}
		} else {
			// Find if Op matches a function
			foundFunc := false
			var matchingArityFuncs []string
			var currentArity int

			for _, f := range mutated.Config.Functions {
				if pt.node.Op == f.Name {
					foundFunc = true
					currentArity = f.Arity
					break
				}
			}

			if foundFunc {
				for _, f := range mutated.Config.Functions {
					if f.Arity == currentArity && f.Name != pt.node.Op {
						matchingArityFuncs = append(matchingArityFuncs, f.Name)
					}
				}
				if len(matchingArityFuncs) > 0 {
					pt.node.Op = matchingArityFuncs[rand.Intn(len(matchingArityFuncs))]
				}
			} else {
				// Treat as constant, replace with random constant or variable
				totalTerminals := len(mutated.Config.Variables) + len(mutated.Config.Constants)
				if totalTerminals > 0 {
					if len(mutated.Config.Variables) > 0 && (len(mutated.Config.Constants) == 0 || rand.Float64() < float64(len(mutated.Config.Variables))/float64(totalTerminals)) {
						pt.node.Op = mutated.Config.Variables[rand.Intn(len(mutated.Config.Variables))]
					} else if len(mutated.Config.Constants) > 0 {
						pt.node.Op = strconv.FormatFloat(mutated.Config.Constants[rand.Intn(len(mutated.Config.Constants))], 'f', -1, 64)
					}
				}
			}
		}
	}

	// Depth protection
	limit := m.MaxDepth
	if limit <= 0 {
		limit = 10
	}

	if mutated.Root.Depth() > limit {
		return g.Copy() // rollback
	}

	return mutated
}

// String returns a human-readable mathematical representation of the node tree.
func (n *GPNode) String() string {
	if n == nil {
		return ""
	}
	if len(n.Children) == 0 {
		return n.Op
	}
	if len(n.Children) == 2 {
		return "(" + n.Children[0].String() + " " + n.Op + " " + n.Children[1].String() + ")"
	}
	if len(n.Children) == 1 {
		return n.Op + "(" + n.Children[0].String() + ")"
	}
	res := n.Op + "("
	for i, child := range n.Children {
		if i > 0 {
			res += ", "
		}
		res += child.String()
	}
	res += ")"
	return res
}

// String returns a human-readable mathematical representation of the entire tree.
func (g *GPGenome) String() string {
	return g.Root.String()
}
