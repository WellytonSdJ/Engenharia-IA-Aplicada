# Regras do agente com GEMINI.md — o manual que o agente lê antes de codar

> Este doc cobre como o agente de código que escreveu o Brag-Bot foi instruído: o arquivo [`.gemini/GEMINI.md`](../.gemini/GEMINI.md) e o Angular CLI MCP. Instruções declarativas para agentes já foram vistas no [módulo 03](../../../modulo03-mcp-na-pratica/03-dev-instructions-agents/docs/01-custom-agents-copilot.md), e o Angular CLI MCP, no [projeto 02](../../02-prototipacao-e-design-to-code/docs/05-iterando-com-o-agente-no-editor.md#o-angular-cli-mcp); aqui o foco é o arquivo de contexto do projeto e o quanto o agente o respeita.
>
> **Em 30 segundos**
>
> - `GEMINI.md` é o **arquivo de contexto** que o Gemini CLI carrega automaticamente em toda sessão naquele projeto.
> - O nosso é um guia de estilo de Angular moderno: standalone sem `standalone: true`, `input()`/`output()`, `OnPush`, reactive forms, `host` em vez de `@HostListener`, WCAG AA.
> - O mesmo conceito existe em outras ferramentas: `CLAUDE.md`, `AGENTS.md`, `copilot-instructions.md`.
> - O código do projeto **desobedece** várias regras. Arquivo de regras orienta; revisão é que garante.

---

## O que é

O [projeto 02](../../02-prototipacao-e-design-to-code/docs/05-iterando-com-o-agente-no-editor.md) repetia em todo prompt: "use Angular 21, use signals, use `@for`, não use hex". Isso funciona, mas é cansativo e fácil de esquecer em um pedido.

O arquivo de contexto resolve: as regras ficam **num arquivo do repositório**, e o agente o lê sozinho no início de cada sessão.

**Analogia: o manual de boas-vindas do time.** Todo dev novo recebe o mesmo documento: "aqui usamos tabs", "PR precisa de teste", "não use a lib X". Você não repete isso em cada conversa. O `GEMINI.md` é esse manual, para o agente.

| Ferramenta | Arquivo de contexto |
| --- | --- |
| Gemini CLI | `GEMINI.md` (aqui em `.gemini/GEMINI.md`) |
| Claude Code | `CLAUDE.md` |
| GitHub Copilot | `.github/copilot-instructions.md` (e os `.agent.md` do [módulo 03](../../../modulo03-mcp-na-pratica/03-dev-instructions-agents/docs/01-custom-agents-copilot.md)) |
| Vários agentes | `AGENTS.md` |

> ✅ **Checkpoint**: regra que vale para **todo** pedido vai para o arquivo de contexto; o prompt fica só com a tarefa.

---

## Como está no projeto

```markdown
<!-- .gemini/GEMINI.md (trechos) -->
## Angular Best Practices

- Always use standalone components over NgModules
- Must NOT set `standalone: true` inside Angular decorators. It's the default in Angular v20+.
- Use signals for state management
- Implement lazy loading for feature routes
- Do NOT use the `@HostBinding` and `@HostListener` decorators. Put host bindings inside the `host` object of the `@Component` or `@Directive` decorator instead

## Accessibility Requirements

- It MUST pass all AXE checks.
- It MUST follow all WCAG AA minimums, including focus management, color contrast, and ARIA attributes.

### Components

- Use `input()` and `output()` functions instead of decorators
- Use `computed()` for derived state
- Set `changeDetection: ChangeDetectionStrategy.OnPush` in `@Component` decorator
- Prefer Reactive forms instead of Template-driven ones

## Templates

- Use native control flow (`@if`, `@for`, `@switch`) instead of `*ngIf`, `*ngFor`, `*ngSwitch`
- Do not assume globals like (`new Date()`) are available.

## Services

- Use the `providedIn: 'root'` option for singleton services
- Use the `inject()` function instead of constructor injection
```

O arquivo tem o formato que funciona para um LLM: **regras curtas e verificáveis**, agrupadas por assunto, com o "faça" e o "não faça" explícitos e, às vezes, o porquê ("It's the default in Angular v20+").

### Arquivo de regras + MCP

```jsonc
// .vscode/mcp.json
"angular-cli": {
  "command": "npx",
  "args": ["-y", "@angular/cli", "mcp"]
}
```

São duas camadas complementares:

| Camada | Diz ao agente | Exemplo |
| --- | --- | --- |
| `GEMINI.md` | **Como este time quer** o código | "Prefira reactive forms" |
| Angular CLI MCP | **Como o Angular funciona** na versão instalada | Doc e boas práticas oficiais |

---

## O código × as regras

O app foi escrito com esse arquivo presente. Confira:

| Regra do `GEMINI.md` | O que o código faz | Onde |
| --- | --- | --- |
| Não definir `standalone: true` | `standalone: true` | `dashboard`, `detail` |
| `OnPush` em todo componente | Nenhum componente tem `changeDetection` | `dashboard`, `detail` |
| Preferir reactive forms | `FormsModule` + `[(ngModel)]` | `dashboard` |
| Signals para estado | `prompt = ''` é propriedade comum | `dashboard` |
| `inject()` em vez de construtor | ✅ respeitado | `brag.service.ts`, `detail` |
| `providedIn: 'root'` | ✅ respeitado | `brag.service.ts` |
| Control flow nativo | ✅ `@if`, `@for`, `@empty` | `dashboard`, `detail` |
| `computed()` para derivados | ✅ `brag = computed(...)` | `detail` |
| Evitar `any` (seção TypeScript) | `post<any>` | `brag.service.ts` |

Metade respeitada, metade não. Por quê?

- **Contexto longo, atenção curta.** Um arquivo de regras compete com o pedido, o código e a resposta. Regras que contrariam o "jeito mais comum" no treino do modelo (`standalone: true` aparece em milhões de exemplos) são as primeiras a escapar.
- **Sem verificação.** Nada no projeto **checa** as regras. Um lint (`@angular-eslint/prefer-on-push-component-change-detection`, `@typescript-eslint/no-explicit-any`) transformaria "o agente deveria" em "o build falha".

> ✅ **Checkpoint**: arquivo de regras aumenta a chance de acerto; **lint e revisão** garantem. Use os dois.

---

## ⚠️ Pegadinhas

- **Regra que ninguém fiscaliza vira sugestão.** Tudo que dá para checar automaticamente (OnPush, `any`, `standalone`) deve virar regra de lint, não só de prompt.
- **Arquivo genérico demais.** O nosso `GEMINI.md` fala de Angular e TypeScript, mas nada sobre **este** projeto: não diz que a chave do Gemini só pode existir no servidor, nem que `flows.ts` não pode ser importado por componentes. As regras mais valiosas são as específicas do projeto.
- **Regra que o próprio arquivo não sustenta.** "It MUST pass all AXE checks" sem nenhum teste de acessibilidade no projeto. Ou entra uma checagem (axe no E2E), ou a regra é decoração.
- **Arquivo de contexto em lugar errado.** Cada ferramenta procura num caminho. Confira na doc da ferramenta se ela lê `.gemini/GEMINI.md`, `GEMINI.md` na raiz ou ambos.

---

## 🧪 Exercício

1. Peça ao agente: "alinhe `dashboard.component.ts` e `detail.component.ts` ao `GEMINI.md`". Confira no diff: sumiu o `standalone: true`? Entrou `OnPush`? O formulário virou reactive?
2. Acrescente ao `GEMINI.md` uma seção **específica do projeto**: onde a IA mora (`src/flows.ts`), quem pode importá-la (só `server.ts`) e como tipar a resposta da API.
3. Ative as regras de lint equivalentes e veja quantos avisos aparecem.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Arquivo de contexto | [`.gemini/GEMINI.md`](../.gemini/GEMINI.md) | Regras por seção, "faça" × "não faça" |
| Angular CLI MCP | [`.vscode/mcp.json`](../.vscode/mcp.json) | `npx @angular/cli mcp` |
| Regras quebradas | [`dashboard.component.ts`](../src/app/dashboard/dashboard.component.ts) | `standalone: true`, `FormsModule`, sem `OnPush` |
| Regras quebradas | [`detail.component.ts`](../src/app/detail/detail.component.ts) | `standalone: true`, sem `OnPush` |
| Regras respeitadas | [`brag.service.ts`](../src/app/services/brag.service.ts) | `inject()`, `providedIn: 'root'` (e o `any`) |

---

⬅️ Anterior: [03 · Front consumindo a IA](./03-front-consumindo-a-ia.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [05 · Glossário](./05-glossario.md)**
