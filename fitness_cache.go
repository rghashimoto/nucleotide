package nucleotide

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"
)

type cacheEntry struct {
	mu      sync.Mutex
	done    bool
	fitness []float64
}

// FitnessCache provides thread-safe caching of fitness scores based on genome serialization.
type FitnessCache struct {
	mu    sync.Mutex
	cache map[string]*cacheEntry
}

// NewFitnessCache creates a new FitnessCache instance.
func NewFitnessCache() *FitnessCache {
	return &FitnessCache{
		cache: make(map[string]*cacheEntry),
	}
}

// GetOrCreateEntry retrieves or creates a cache entry for the given genome key.
// It returns the entry's mutex, its completion status pointer, and the pointer to its fitness slice.
func (c *FitnessCache) GetOrCreateEntry(key string) (*sync.Mutex, *bool, *[]float64) {
	c.mu.Lock()
	entry, ok := c.cache[key]
	if !ok {
		entry = &cacheEntry{}
		c.cache[key] = entry
	}
	c.mu.Unlock()
	return &entry.mu, &entry.done, &entry.fitness
}

// genomeToKey generates a unique and deterministic string key representing the genome.
func genomeToKey(g Genome) string {
	if g == nil {
		return ""
	}

	switch genome := g.(type) {
	case BitGenome:
		var sb strings.Builder
		sb.WriteString("bit:")
		for _, b := range genome {
			if b {
				sb.WriteByte('1')
			} else {
				sb.WriteByte('0')
			}
		}
		return sb.String()

	case FloatGenome:
		var sb strings.Builder
		sb.WriteString("float:")
		for i, f := range genome {
			if i > 0 {
				sb.WriteByte(',')
			}
			sb.WriteString(strconv.FormatFloat(f, 'g', -1, 64))
		}
		return sb.String()

	case SequenceGenome:
		var sb strings.Builder
		sb.WriteString("seq:")
		for i, v := range genome {
			if i > 0 {
				sb.WriteByte(',')
			}
			sb.WriteString(strconv.Itoa(v))
		}
		return sb.String()

	case CompositeGenome:
		keys := make([]string, 0, len(genome))
		for k := range genome {
			keys = append(keys, k)
		}
		sort.Strings(keys)

		var sb strings.Builder
		sb.WriteString("comp{")
		for i, k := range keys {
			if i > 0 {
				sb.WriteByte(';')
			}
			sb.WriteString(k)
			sb.WriteByte(':')
			sb.WriteString(genomeToKey(genome[k]))
		}
		sb.WriteByte('}')
		return sb.String()

	case interface{ GetIndices() []int }:
		indices := genome.GetIndices()
		var sb strings.Builder
		sb.WriteString("cat:")
		for i, v := range indices {
			if i > 0 {
				sb.WriteByte(',')
			}
			sb.WriteString(strconv.Itoa(v))
		}
		return sb.String()

	case interface{ String() string }:
		return "str:" + genome.String()

	default:
		return fmt.Sprintf("fallback:%+v", g)
	}
}
