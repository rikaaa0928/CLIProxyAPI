package registry

import (
	"slices"
	"testing"

	"github.com/MoeForge/moego/json"
)

func TestDetectChangedProviders_CodexConfigurationUpdate(t *testing.T) {
	oldData := &staticModelsJSON{
		CodexFree: []*ModelInfo{{ID: "gpt-6-luna"}},
	}
	newData := &staticModelsJSON{
		CodexFree: []*ModelInfo{{ID: "gpt-6-luna", SupportConfigurationUpdate: true}},
	}

	changed := detectChangedProviders(oldData, newData)
	if len(changed) != 1 || changed[0] != "codex" {
		t.Fatalf("configuration_update-only change: got providers %v, want [codex]", changed)
	}
}

func TestDetectChangedProviders_KimiAliases(t *testing.T) {
	oldData := &staticModelsJSON{
		Kimi: []*ModelInfo{{ID: "kimi-k2"}},
	}
	newData := &staticModelsJSON{
		Kimi: []*ModelInfo{{ID: "kimi-k2"}, {ID: "kimi-k3"}},
	}

	changed := detectChangedProviders(oldData, newData)
	expected := map[string]bool{
		"kimi":     false,
		"kimi-ai":  false,
		"kimi.ai":  false,
		"kimi.com": false,
	}

	for _, p := range changed {
		if _, ok := expected[p]; ok {
			expected[p] = true
		}
	}

	for p, found := range expected {
		if !found {
			t.Errorf("expected changed provider %q to be reported, got %v", p, changed)
		}
	}
}

func TestGemini4NeonRegisteredAcrossChannels(t *testing.T) {
	for _, tc := range []struct {
		channel string
		modelID string
	}{
		{channel: "gemini", modelID: "gemini-4-neon"},
		{channel: "vertex", modelID: "gemini-4-neon"},
		{channel: "aistudio", modelID: "gemini-4-neon"},
		{channel: "antigravity", modelID: "gemini-4-neon-xhigh"},
	} {
		t.Run(tc.channel, func(t *testing.T) {
			info := LookupStaticModelInfoByChannel(tc.modelID, tc.channel)
			if info == nil {
				t.Fatalf("missing %s in channel %s", tc.modelID, tc.channel)
			}
			if info.Thinking == nil || !slices.Contains(info.Thinking.Levels, "xhigh") {
				t.Fatalf("%s/%s thinking levels = %+v, want xhigh included", tc.channel, tc.modelID, info.Thinking)
			}
			if info.NativeCapabilities == nil || info.NativeCapabilities.WebSearch == nil || !*info.NativeCapabilities.WebSearch {
				t.Fatalf("%s/%s missing native web_search capability: %+v", tc.channel, tc.modelID, info.NativeCapabilities)
			}
		})
	}
}

func TestPublishCatalogBytesLocalPrimaryRemoteIncremental(t *testing.T) {
	original := getModels()
	t.Cleanup(func() {
		modelsCatalogStore.mu.Lock()
		modelsCatalogStore.data = original
		modelsCatalogStore.mu.Unlock()
	})

	// 1. Remote omits gemini-4-neon, downgrades gemini-4-hydrogen thinking levels,
	//    and adds a new remote-only model remote-gemini-5-alpha.
	remote1 := &staticModelsJSON{
		Gemini: []*ModelInfo{
			{ID: "gemini-4-argon", DisplayName: "Remote Argon Override", ContextLength: 1000},
		},
		Vertex: []*ModelInfo{
			{
				ID:            "gemini-4-hydrogen",
				DisplayName:   "Remote Hydrogen Downgraded",
				ContextLength: 2048,
				Thinking:      &ThinkingSupport{Levels: []string{"low", "medium", "high"}},
			},
			{
				ID:            "remote-gemini-5-alpha",
				DisplayName:   "Remote Gemini 5 Alpha",
				ContextLength: 1048576,
			},
		},
	}
	payload1, err := json.Marshal(remote1)
	if err != nil {
		t.Fatal(err)
	}
	changed1, err := publishCatalogBytes(payload1)
	if err != nil {
		t.Fatalf("publishCatalogBytes #1 failed: %v", err)
	}
	if !slices.Contains(changed1, "vertex") {
		t.Fatalf("changed #1 = %v, want vertex included", changed1)
	}
	if slices.Contains(changed1, "gemini") {
		t.Fatalf("changed #1 unexpectedly reported gemini when only local-primary overrides existed: %v", changed1)
	}

	// Local models absent from remote remain intact.
	if got := LookupStaticModelInfoByChannel("gemini-4-neon", "gemini"); got == nil {
		t.Fatal("local gemini/gemini-4-neon was dropped by remote catalog")
	}
	if got := LookupStaticModelInfoByChannel("gemini-4-neon", "vertex"); got == nil {
		t.Fatal("local vertex/gemini-4-neon was dropped by remote catalog")
	}
	if got := LookupStaticModelInfoByChannel("gemini-4-neon", "aistudio"); got == nil {
		t.Fatal("local aistudio/gemini-4-neon was dropped by remote catalog")
	}

	// Local fields override remote conflicts.
	argon := LookupStaticModelInfoByChannel("gemini-4-argon", "gemini")
	if argon == nil || argon.DisplayName != "Gemini 4 Argon" || argon.ContextLength != 1048576 {
		t.Fatalf("local gemini-4-argon overwritten by remote: %+v", argon)
	}
	hydrogen := LookupStaticModelInfoByChannel("gemini-4-hydrogen", "vertex")
	if hydrogen == nil || hydrogen.Thinking == nil || !slices.Contains(hydrogen.Thinking.Levels, "xhigh") || hydrogen.ContextLength != 1048576 {
		t.Fatalf("local gemini-4-hydrogen overwritten by remote: %+v", hydrogen)
	}

	// New remote-only model is appended incrementally.
	if got := LookupStaticModelInfoByChannel("remote-gemini-5-alpha", "vertex"); got == nil {
		t.Fatal("expected remote-only model remote-gemini-5-alpha to be merged")
	}

	// 2. Subsequent remote update replaces remote-only model with another without dropping local models.
	remote2 := &staticModelsJSON{
		Vertex: []*ModelInfo{
			{ID: "remote-gemini-5-beta", DisplayName: "Remote Gemini 5 Beta", ContextLength: 1048576},
		},
	}
	payload2, err := json.Marshal(remote2)
	if err != nil {
		t.Fatal(err)
	}
	changed2, err := publishCatalogBytes(payload2)
	if err != nil {
		t.Fatalf("publishCatalogBytes #2 failed: %v", err)
	}
	if !slices.Contains(changed2, "vertex") {
		t.Fatalf("changed #2 = %v, want vertex included", changed2)
	}
	if got := LookupStaticModelInfoByChannel("remote-gemini-5-alpha", "vertex"); got != nil {
		t.Fatalf("stale remote-only model was not removed on remote update: %+v", got)
	}
	if got := LookupStaticModelInfoByChannel("remote-gemini-5-beta", "vertex"); got == nil {
		t.Fatal("expected remote-gemini-5-beta after second refresh")
	}
	if got := LookupStaticModelInfoByChannel("gemini-4-neon", "vertex"); got == nil {
		t.Fatal("local vertex/gemini-4-neon lost after second refresh")
	}
	for _, tc := range []struct {
		channel string
		modelID string
	}{
		{channel: "gemini", modelID: "gemini-helium"},
		{channel: "gemini-interactions", modelID: "gemini-helium"},
		{channel: "vertex", modelID: "gemini-helium"},
		{channel: "aistudio", modelID: "gemini-helium"},
		{channel: "antigravity", modelID: "gemini-helium-xhigh"},
	} {
		if got := LookupStaticModelInfoByChannel(tc.modelID, tc.channel); got == nil {
			t.Fatalf("local %s/%s lost after second refresh", tc.channel, tc.modelID)
		}
	}
}

func TestGeminiHeliumRegisteredAcrossChannels(t *testing.T) {
	apiLevels := []string{"minimal", "low", "medium", "high", "xhigh"}
	antigravityLevels := []string{"low", "medium", "high", "xhigh"}

	for _, tc := range []struct {
		channel    string
		modelID    string
		wantLevels []string
	}{
		{channel: "gemini", modelID: "gemini-helium", wantLevels: apiLevels},
		{channel: "gemini-interactions", modelID: "gemini-helium", wantLevels: apiLevels},
		{channel: "vertex", modelID: "gemini-helium", wantLevels: apiLevels},
		{channel: "aistudio", modelID: "gemini-helium", wantLevels: apiLevels},
		{channel: "antigravity", modelID: "gemini-helium-xhigh", wantLevels: antigravityLevels},
		{channel: "copilot", modelID: "gemini-helium", wantLevels: apiLevels},
	} {
		t.Run(tc.channel, func(t *testing.T) {
			info := LookupStaticModelInfoByChannel(tc.modelID, tc.channel)
			if info == nil {
				t.Fatalf("missing %s in channel %s", tc.modelID, tc.channel)
			}
			if info.ContextLength != 1048576 || info.MaxCompletionTokens != 65536 {
				t.Fatalf("%s/%s limits = (%d, %d), want (1048576, 65536)", tc.channel, tc.modelID, info.ContextLength, info.MaxCompletionTokens)
			}
			if info.Thinking == nil || !slices.Equal(info.Thinking.Levels, tc.wantLevels) {
				t.Fatalf("%s/%s thinking levels = %+v, want %v", tc.channel, tc.modelID, info.Thinking, tc.wantLevels)
			}
			if info.Thinking.Min != 0 || info.Thinking.Max != 0 || info.Thinking.DynamicAllowed {
				t.Fatalf("%s/%s unexpected budget/dynamic thinking config (Helium rejects thinking_budget): %+v", tc.channel, tc.modelID, info.Thinking)
			}
			if tc.channel != "copilot" {
				if info.NativeCapabilities == nil || info.NativeCapabilities.WebSearch == nil || !*info.NativeCapabilities.WebSearch {
					t.Fatalf("%s/%s missing native web_search capability: %+v", tc.channel, tc.modelID, info.NativeCapabilities)
				}
			}
		})
	}
}
