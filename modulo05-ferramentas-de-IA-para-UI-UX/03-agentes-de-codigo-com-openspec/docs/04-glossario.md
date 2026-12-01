# Glossário — 03-agentes-de-codigo-com-openspec

Termos já cobertos no [glossário do projeto 02](../../02-prototipacao-e-design-to-code/docs/06-glossario.md) (signals, standalone, ARIA) não são repetidos aqui. Spec-Driven Development e Spec Kit estão no [glossário do módulo 04, projeto 01](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/10-glossario.md); skills, no do [módulo 03, projeto 04](../../../modulo03-mcp-na-pratica/04-skills/docs/03-glossario.md).

---

## OpenSpec

| Termo | Definição |
| --- | --- |
| **OpenSpec** | Ferramenta de spec-driven leve, baseada em changes e deltas, com CLI `openspec`. |
| **Change** | Pasta de uma mudança em `openspec/changes/<nome>/`. |
| **Proposal** | `proposal.md`: por quê, o que muda, capabilities novas/modificadas, impacto. |
| **Design** | `design.md`: contexto, goals, **non-goals**, decisões, riscos. |
| **Tasks** | `tasks.md`: checklist numerado que o agente marca com `[x]`. |
| **Capability** | Unidade de comportamento com spec própria (`cfp-submission`, `cfp-dashboard`). |
| **Delta spec** | Spec do change que descreve só a diferença (`ADDED`/`MODIFIED`/`REMOVED Requirements`). |
| **Spec viva** | `openspec/specs/<capability>/spec.md`: o comportamento atual, consolidado. |
| **Archive** | Mover o change para `archive/AAAA-MM-DD-nome` e fundir os deltas nas specs vivas. |
| **Requirement / Scenario** | Requisito (MUST/SHALL) e seus casos WHEN/THEN. |
| **Non-goal** | O que o change declara que **não** vai fazer. |
| **`/opsx:propose`, `apply`, `archive`, `explore`** | Comandos de barra que guiam o agente pelo processo. |
| **Brownfield** | Projeto que já existe e muda aos poucos (oposto de *greenfield*). |

---

## Monorepo e Nx

| Termo | Definição |
| --- | --- |
| **Monorepo** | Vários apps e libs num repositório só. |
| **Nx** | Ferramenta de monorepo: projetos, targets, cache e plugins. |
| **App × lib** | App é executado; lib é importada. |
| **Target** | Tarefa de um projeto (`serve`, `build`, `test`, `e2e`). |
| **Target inferido** | Criado por um plugin a partir da configuração de uma ferramenta. |
| **`dependsOn`** | Targets que precisam rodar antes. |
| **Path alias** | Entrada em `paths` do tsconfig que mapeia `@cfp-platform/shared-types` para o código da lib. |
| **Proxy de dev** | `proxy.conf.json`: o dev server repassa `/api` para a API. |

---

## NestJS e validação

| Termo | Definição |
| --- | --- |
| **NestJS** | Framework Node com controllers, services, módulos e injeção de dependência. |
| **Controller** | Classe que expõe rotas (`@Controller`, `@Post`, `@Get`). |
| **Service / provider** | Classe `@Injectable()` com a lógica; injetada no controller. |
| **DTO** | *Data Transfer Object*: formato do dado que entra ou sai. |
| **`class-validator`** | Biblioteca de validação por decorators (`@IsEmail`, `@IsNotEmpty`). |
| **`ValidationPipe`** | Pipe do Nest que roda o `class-validator` e devolve 400 se falhar. |
| **`transform`** | Opção do pipe que converte o JSON numa instância do DTO. |
| **`whitelist`** | Opção do pipe que remove campos sem decorator. |
| **`setGlobalPrefix`** | Prefixo aplicado a todas as rotas (`/api`). |

---

## Front-end

| Termo | Definição |
| --- | --- |
| **`HttpClient`** | Cliente HTTP do Angular; devolve Observables (`subscribe`). |
| **Union type de status** | `'idle' \| 'loading' \| 'success' \| 'error'` em vez de vários booleans. |
| **`role="status"` / `aria-busy`** | Anunciam carregamento sem interromper o usuário. |
| **`aria-live="polite"`** | Anuncia mudanças no contêiner quando o leitor de tela estiver livre. |
| **Reactive forms** | Formulário definido no TypeScript (`FormBuilder`, `Validators`). |
| **Template-driven forms** | Formulário definido no template (`ngModel`). |

---

⬅️ Anterior: [03 · Feature fullstack guiada por spec](./03-feature-fullstack-guiada-por-spec.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: projeto 04, [Por onde começar](../../04-testes-e2e-com-ia/docs/00-START-HERE.md)**
