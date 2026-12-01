# OpenSpec — a spec que o agente lê, executa e arquiva

> Este doc cobre o tema da unidade: o **OpenSpec** como processo para guiar um agente de código. Ele é primo do Spec Kit, visto no [módulo 04](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/01-spec-driven-com-spec-kit.md); aqui cobrimos o que é diferente. Arquivos: [`openspec/`](../openspec/specs/cfp-submission/spec.md) e [`.agent/`](../.agent/workflows/opsx-propose.md).
>
> **Em 30 segundos**
>
> - Cada mudança é um **change**: uma pasta com `proposal.md` (por quê), `design.md` (como), `tasks.md` (passos) e `specs/` (requisitos com cenários).
> - As specs do change são **deltas** (`## ADDED Requirements`): descrevem só o que muda.
> - Ao terminar, `/opsx:archive` move o change para `archive/` e **funde** os deltas nas **specs vivas** (`openspec/specs/`).
> - O agente aprende o processo por **skills** e **workflows** em `.agent/`: `/opsx:propose`, `/opsx:apply`, `/opsx:archive`, `/opsx:explore`.

---

## O que é

**Analogia: a ordem de serviço da oficina.** Você não chega e diz "mexe no carro". O atendente abre uma OS: o problema (proposal), o que vai ser feito e com quais peças (design), a lista de passos (tasks) e o critério de "pronto" (cenários). O mecânico (agente) executa a OS, ticando item por item. No fim, a OS vai para o arquivo, e o **histórico do carro** (specs vivas) é atualizado.

```text
openspec/
├── specs/                        ← o estado ATUAL do sistema (specs vivas)
│   ├── cfp-submission/spec.md
│   └── cfp-dashboard/spec.md
└── changes/
    ├── <change-ativo>/           ← mudanças em andamento
    └── archive/
        ├── 2026-03-31-add-cfp-feature/
        │   ├── .openspec.yaml    (schema: spec-driven)
        │   ├── proposal.md       por quê + o que muda + impacto
        │   ├── design.md         goals / non-goals / decisões / riscos
        │   ├── tasks.md          checklist [x]
        │   └── specs/cfp-submission/spec.md   ← DELTA
        └── 2026-03-31-add-cfp-dashboard/ ...
```

> ✅ **Checkpoint**: change = OS de uma mudança. Specs vivas = histórico do sistema. Archive = OS fechada que atualizou o histórico.

---

## OpenSpec × Spec Kit

| | Spec Kit ([módulo 04](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/01-spec-driven-com-spec-kit.md)) | OpenSpec (aqui) |
| --- | --- | --- |
| Unidade de trabalho | Feature numerada (`specs/009-semantic-memory/`) | Change nomeado (`changes/add-cfp-dashboard/`) |
| Regras do projeto | **Constituição** com gates | Não há constituição; o contexto vem do código e do design |
| Requisitos | `spec.md` completo por feature | **Delta**: `ADDED` / `MODIFIED` / `REMOVED` |
| Estado atual do sistema | Soma das specs das features | **Specs vivas** atualizadas no archive |
| Peso | Mais etapas (specify, plan, tasks, analyze...) | Mais leve: propose → apply → archive |
| Bom para | Projeto novo, com regras fortes | Projeto existente que muda aos poucos (*brownfield*) |

O ponto mais forte do OpenSpec é o **delta**: num sistema que já existe, você não reescreve a spec inteira para mudar um botão. Você escreve "acrescentei isto", e o archive cuida de juntar.

---

## Como está no projeto

### Proposal: por quê e o quê

```markdown
<!-- openspec/changes/archive/2026-03-31-add-cfp-dashboard/proposal.md (trecho) -->
## Capabilities

### New Capabilities
- `cfp-dashboard`: A new capability for listing and viewing all submitted talks, including speaker details and talk titles.

### Modified Capabilities
- `cfp-submission`: Modified to include a navigation link/button to the dashboard, ensuring seamless transition between submission and viewing.
```

**Capability** é a unidade de spec viva: uma pasta em `openspec/specs/`. O proposal declara quais capabilities nascem e quais mudam.

### Design: decisões e o que **não** fazer

```markdown
<!-- openspec/changes/archive/2026-03-31-add-cfp-feature/design.md (trecho) -->
**Non-Goals:**
- Implementation of a persistent database (in-memory storage is sufficient for now).
- User authentication or authorization for the submission form.
- Advanced form features like file uploads (slides/resumes).
```

Os **non-goals** são a parte mais útil para um agente: sem eles, o modelo "ajuda" criando banco, login e upload que ninguém pediu.

### Delta spec: requisitos com cenários

```markdown
<!-- openspec/changes/archive/2026-03-31-add-cfp-feature/specs/cfp-submission/spec.md (trecho) -->
## ADDED Requirements

### Requirement: Frontend Submission State

The UI MUST provide reactive feedback and prevent redundant submissions.

#### Scenario: Submitting State
- **WHEN** the user triggers the submission action
- **THEN** the `submissionStatus` signal MUST transition to `'loading'`, and the submit button MUST be disabled via its `[disabled]` property linked to the status signal.
```

Cada **requirement** tem **scenarios** no formato WHEN/THEN: é um teste escrito em português (bom, em inglês). O [doc 03](./03-feature-fullstack-guiada-por-spec.md) mostra cada cenário virando código.

### Tasks: o checklist que o agente marca

```markdown
<!-- openspec/changes/archive/2026-03-31-add-cfp-feature/tasks.md (trecho) -->
- [x] 2.2 Define signals for the form's data (`name`, `email`, `talkTitle`, `isGDE`) and the `submissionStatus`.
- [x] 2.3 Create the HTML template using semantic tags and WAI-ARIA attributes (`aria-label`, `role="alert"`).
- [x] 2.4 Implement the submission logic using `HttpClient` to communicate with the API.
```

### Archive: o delta vira spec viva

Depois do archive, [`openspec/specs/cfp-submission/spec.md`](../openspec/specs/cfp-submission/spec.md) contém os requisitos do primeiro change **e** o `Dashboard Navigation` que o segundo change acrescentou. Quem quer saber "o que o envio de palestra faz hoje?" lê um arquivo só, sem garimpar changes antigos.

```text
change add-cfp-feature   ── ADDED: validação, estado, ARIA ──┐
                                                             ├─► specs/cfp-submission/spec.md
change add-cfp-dashboard ── ADDED: navegação p/ dashboard ───┘
```

> ✅ **Checkpoint**: delta no change, consolidado na spec viva. Ler `openspec/specs/` = saber o comportamento atual.

---

## Como o agente aprende o processo: `.agent/`

O OpenSpec instala no projeto **skills** (o formato `SKILL.md` do [módulo 03](../../../modulo03-mcp-na-pratica/04-skills/docs/01-formato-skill-md.md)) e **workflows** (comandos de barra):

| Comando | Arquivo | O que o agente faz |
| --- | --- | --- |
| `/opsx:explore` | [`opsx-explore.md`](../.agent/workflows/opsx-explore.md) | Modo "parceiro de pensamento": lê código, compara opções, **não implementa** |
| `/opsx:propose` | [`opsx-propose.md`](../.agent/workflows/opsx-propose.md) | `openspec new change`, gera proposal, design, specs e tasks |
| `/opsx:apply` | [`opsx-apply.md`](../.agent/workflows/opsx-apply.md) | Lê os artefatos, implementa task a task, marca `[x]`, **pausa** se algo estiver ambíguo |
| `/opsx:archive` | [`opsx-archive.md`](../.agent/workflows/opsx-archive.md) | Confere tasks pendentes, oferece sincronizar os deltas, move para `archive/AAAA-MM-DD-nome` |

Um trecho que mostra o espírito do `apply`:

```markdown
<!-- .agent/workflows/opsx-apply.md (trecho) -->
**Pause if:**
- Task is unclear → ask for clarification
- Implementation reveals a design issue → suggest updating artifacts
- Error or blocker encountered → report and wait for guidance
```

As skills chamam a CLI `openspec` (`openspec status --change ... --json`, `openspec instructions apply ...`) para saber em que pé está o change. O agente não precisa "lembrar" do processo: o processo está escrito no repositório.

---

## ⚠️ Pegadinhas

- **Código sem change.** O cadastro de eventos (`event-registration`, `EventController`, `EventDTO`) está no código e **não** tem change nem spec viva. Para quem lê `openspec/specs/`, essa feature não existe. Spec-driven só funciona se **toda** mudança passa por ele.
- **Spec viva com cabeçalho de delta.** A `specs/cfp-submission/spec.md` ainda diz `## ADDED Requirements`, herança do delta. Não quebra nada, mas a spec viva deveria descrever o estado, não a mudança.
- **Archive sem sincronizar.** O workflow permite arquivar "sem sync". Aí a spec viva fica desatualizada e ninguém percebe. Sincronize sempre, a menos que tenha um bom motivo.
- **Proposal que deixa decisão para o agente.** O design do dashboard diz "If the user specifically wants `CfpController`, we will verify if a rename is preferred". Ambiguidade no design vira pergunta (ou chute) no `apply`.

---

## 🧪 Exercício

Escreva o change que faltou, **retroativo**, para o cadastro de eventos:

1. Crie `openspec/changes/add-event-registration/` com `proposal.md` (capability nova `event-registration`), `design.md` (non-goals: sem edição, sem persistência), `specs/event-registration/spec.md` com cenários WHEN/THEN para sucesso e para cada validação (`nome`, `endereco`, `capacidade ≥ 1`, `data`) e `tasks.md` com tudo `[x]`.
2. Confira cada cenário contra [`event-registration.component.html`](../frontend/src/app/event-registration/event-registration.component.html) e [`create-event.dto.ts`](../api/src/app/create-event.dto.ts). Achou alguma regra que só existe no front ou só no back?
3. Arquive e veja nascer `openspec/specs/event-registration/spec.md`.

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Proposal | [`add-cfp-dashboard/proposal.md`](../openspec/changes/archive/2026-03-31-add-cfp-dashboard/proposal.md) | New × Modified capabilities |
| Design e non-goals | [`add-cfp-feature/design.md`](../openspec/changes/archive/2026-03-31-add-cfp-feature/design.md) | O que **não** fazer |
| Delta spec | [`add-cfp-feature/specs/cfp-submission/spec.md`](../openspec/changes/archive/2026-03-31-add-cfp-feature/specs/cfp-submission/spec.md) | `ADDED`, WHEN/THEN |
| Tasks | [`add-cfp-feature/tasks.md`](../openspec/changes/archive/2026-03-31-add-cfp-feature/tasks.md) | Checklist numerado |
| Spec viva | [`openspec/specs/cfp-submission/spec.md`](../openspec/specs/cfp-submission/spec.md) | Dois changes consolidados |
| Workflows | [`.agent/workflows/`](../.agent/workflows/opsx-apply.md) | `propose`, `apply`, `archive`, `explore` |
| Skills | [`.agent/skills/openspec-propose/SKILL.md`](../.agent/skills/openspec-propose/SKILL.md) | Chamadas à CLI `openspec` |

---

⬅️ Anterior: [01 · Monorepo Nx e contrato compartilhado](./01-monorepo-nx-e-contrato-compartilhado.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [03 · Feature fullstack guiada por spec](./03-feature-fullstack-guiada-por-spec.md)**
