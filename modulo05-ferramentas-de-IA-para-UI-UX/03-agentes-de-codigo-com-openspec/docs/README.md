# Documentação — 03-agentes-de-codigo-com-openspec

Os projetos 01 e 02 usaram a IA para refinar requisito e gerar telas, um pedido de cada vez. Este projeto dá o passo seguinte: um **agente de código** implementa features **fullstack** inteiras (API + front + testes) a partir de uma especificação escrita antes, com o **OpenSpec**. O produto é uma plataforma de Call for Papers num monorepo Nx.

> **Estado atual:** 2 changes OpenSpec arquivados (`add-cfp-feature`, `add-cfp-dashboard`) e 2 specs vivas (`cfp-submission`, `cfp-dashboard`). Testes: validação do DTO na API (Jest) e estado do formulário no front. A feature de eventos existe no código **sem** change (ver 🧪 no doc 02).

Comece por [00-START-HERE.md](./00-START-HERE.md).

---

## Documentos deste projeto

| Documento | Conteúdo |
| --- | --- |
| [00-START-HERE.md](./00-START-HERE.md) | A pergunta da unidade, trilha, mapa do código e como rodar |
| [01-monorepo-nx-e-contrato-compartilhado.md](./01-monorepo-nx-e-contrato-compartilhado.md) | Nx, apps × libs, `SpeakerDTO` como fonte única para front e back, proxy de dev |
| [02-openspec.md](./02-openspec.md) | Spec-driven leve: change, proposal/design/tasks, delta specs, archive, specs vivas e os comandos `/opsx:*` do agente |
| [03-feature-fullstack-guiada-por-spec.md](./03-feature-fullstack-guiada-por-spec.md) | Da spec ao código: DTO + `ValidationPipe` no NestJS, signals e ARIA no Angular, testes que provam os cenários |
| [04-glossario.md](./04-glossario.md) | Termos novos do projeto |

## O que já está documentado antes (não repetido aqui)

| Documento | Conteúdo |
| --- | --- |
| [modulo04 / 01-spec-driven-com-spec-kit.md](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/01-spec-driven-com-spec-kit.md) | Spec-Driven Development com Spec Kit. O OpenSpec é comparado com ele no doc 02 |
| [modulo03 / 01-formato-skill-md.md](../../../modulo03-mcp-na-pratica/04-skills/docs/01-formato-skill-md.md) | O formato `SKILL.md`, usado pelas skills do OpenSpec em `.agent/skills/` |
| [modulo03 / 01-custom-agents-copilot.md](../../../modulo03-mcp-na-pratica/03-dev-instructions-agents/docs/01-custom-agents-copilot.md) | Instruções declarativas para agentes de código |
| [02 / 02-figma-para-codigo.md](../../02-prototipacao-e-design-to-code/docs/02-figma-para-codigo.md) | Angular moderno: standalone, signals, `@if`/`@for` |
| [02 / 04-componentes-acessiveis-com-ia.md](../../02-prototipacao-e-design-to-code/docs/04-componentes-acessiveis-com-ia.md) | WAI-ARIA, `role="alert"` e foco |

---

## Contexto do projeto

| Tecnologia | Papel neste projeto |
| --- | --- |
| Nx | **Nova.** Monorepo: apps, libs, targets inferidos por plugin, `nx serve`/`nx test` |
| NestJS | **Nova** na wiki. API com controllers, services, DI e pipes |
| `class-validator` / `class-transformer` | **Novas.** Validação declarativa do corpo da requisição com decorators |
| OpenSpec | **Nova.** Spec-driven leve: changes com proposal/design/tasks/specs |
| Angular 21 | Já existia (projeto 02); agora com `HttpClient`, `ReactiveForms` e rotas entre telas |
| Jest | Testes da API e do front |
| Playwright / Jest E2E | Esqueletos gerados pelo Nx; o E2E de verdade chega no [projeto 04](../../04-testes-e2e-com-ia/docs/00-START-HERE.md) |

### Contrato HTTP

| Rota | Corpo | Respostas |
| --- | --- | --- |
| `POST /api/speakers` | `{ name, email, talkTitle, isGDE }` | 201 com `SpeakerDTO`; 400 com erros de validação |
| `GET /api/speakers` | — | 200 com `SpeakerDTO[]` |
| `POST /api/events` | `{ nome, endereco, capacidade, data }` | 201 com `EventDTO`; 400 |
| `GET /api/events` | — | 200 com `EventDTO[]` |

---

⬅️ Anterior: [02 · Glossário](../../02-prototipacao-e-design-to-code/docs/06-glossario.md) · **➡️ Próximo passo: [00 · Por onde começar](./00-START-HERE.md)**
