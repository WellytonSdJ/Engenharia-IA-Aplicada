# Por onde começar

Terceiro projeto do módulo 05. O [projeto 02](../../02-prototipacao-e-design-to-code/docs/00-START-HERE.md) gerou telas com pedidos pequenos ao agente. Funcionou, mas também mostrou o limite: pedidos cumpridos pela metade, regra de negócio que se perdeu no caminho, nenhum registro do **porquê** de cada decisão.

---

## O que estamos construindo e por quê

A pergunta desta unidade:

> **"Como fazer um agente de código implementar uma feature inteira (API, tela, testes) sem se perder, e deixando rastro?"**

A resposta é escrever a intenção **antes**, num formato que o agente sabe ler e executar: um *change* do **OpenSpec**. O produto é uma plataforma de **Call for Papers**: palestrantes enviam propostas, a organização vê um dashboard.

| Change | O que acrescenta | Por quê |
| --- | --- | --- |
| [`add-cfp-feature`](../openspec/changes/archive/2026-03-31-add-cfp-feature/proposal.md) | `POST /api/speakers` validado + formulário de envio com signals e ARIA | A capacidade central do produto: receber propostas |
| [`add-cfp-dashboard`](../openspec/changes/archive/2026-03-31-add-cfp-dashboard/proposal.md) | `GET /api/speakers` + dashboard com loading/erro/vazio + navegação | Ver o que chegou |
| *(sem change)* | Cadastro de local do evento (`/event/new`, `/api/events`) | Base para os testes do [projeto 04](../../04-testes-e2e-com-ia/docs/00-START-HERE.md) |

---

## Trilha de leitura

| # | Documento | Por que ler |
| --- | --- | --- |
| 0 | [Spec Kit no módulo 04](../../../modulo04-criacao-agentes-autonomos/01-padroes-de-raciocinio-e-execucao/docs/01-spec-driven-com-spec-kit.md) (recomendado) e trilha do [projeto 02](../../02-prototipacao-e-design-to-code/docs/00-START-HERE.md#trilha-de-leitura) | Spec-driven e Angular moderno não são re-explicados |
| 1 | [01-monorepo-nx-e-contrato-compartilhado.md](./01-monorepo-nx-e-contrato-compartilhado.md) | Onde as coisas moram e por que front e back compartilham um tipo |
| 2 | [02-openspec.md](./02-openspec.md) | O tema da unidade: o processo que guia o agente |
| 3 | [03-feature-fullstack-guiada-por-spec.md](./03-feature-fullstack-guiada-por-spec.md) | Cada cenário da spec virando código e teste |
| 4 | [04-glossario.md](./04-glossario.md) | Consulta rápida |

---

## Mapa do código

| Arquivo | Change | O que faz |
| --- | --- | --- |
| [`nx.json`](../nx.json), [`tsconfig.base.json`](../tsconfig.base.json) | — | Plugins do Nx e o alias `@cfp-platform/shared-types` |
| [`shared-types/src/lib/speaker.dto.ts`](../shared-types/src/lib/speaker.dto.ts) | feature | O contrato `SpeakerDTO` |
| [`api/src/app/create-speaker.dto.ts`](../api/src/app/create-speaker.dto.ts) | feature | DTO de entrada com decorators de validação |
| [`api/src/app/speaker.controller.ts`](../api/src/app/speaker.controller.ts), [`speaker.service.ts`](../api/src/app/speaker.service.ts) | feature + dashboard | `POST` e `GET /speakers`, memória |
| [`api/src/app/speaker.controller.spec.ts`](../api/src/app/speaker.controller.spec.ts) | feature | Prova o 400 |
| [`frontend/src/app/cfp-submission/`](../frontend/src/app/cfp-submission/cfp-submission.component.ts) | feature + dashboard | Formulário com `submissionStatus` |
| [`frontend/src/app/cfp-dashboard/`](../frontend/src/app/cfp-dashboard/cfp-dashboard.component.ts) | dashboard | Lista com loading/erro/vazio |
| [`frontend/src/app/app.routes.ts`](../frontend/src/app/app.routes.ts), [`app.html`](../frontend/src/app/app.html) | dashboard | Rotas e menu |
| [`frontend/proxy.conf.json`](../frontend/proxy.conf.json) | — | `/api` → `localhost:3000` em dev |
| [`shared-types/src/lib/event.dto.ts`](../shared-types/src/lib/event.dto.ts), [`api/src/app/event.*`](../api/src/app/event.controller.ts), [`frontend/src/app/event-registration/`](../frontend/src/app/event-registration/event-registration.component.ts) | *(nenhum)* | Cadastro de local do evento |
| [`openspec/`](../openspec/specs/cfp-submission/spec.md) | — | Changes arquivados + specs vivas |
| [`.agent/skills/`](../.agent/skills/openspec-propose/SKILL.md), [`.agent/workflows/`](../.agent/workflows/opsx-apply.md) | — | Como o agente executa `/opsx:*` |

---

## O fluxo em uma linha

```text
/opsx:propose "add cfp" ─► proposal + design + specs + tasks ─► (revisão humana)
  ─► /opsx:apply ─► agente implementa task a task, marcando [x]
  ─► /opsx:archive ─► change vai para archive/ e as specs vivas são atualizadas
```

---

## Como rodar e ver o que importa

```bash
npm install
npx nx serve frontend    # sobe API (3000) + front (4200)
npx nx test api
```

1. Abra `http://localhost:4200/talks/new`, envie com um e-mail inválido (`a@b`): o erro de validação da API aparece num `role="alert"`.
2. Envie uma proposta válida e clique em **View Dashboard**: ela está na tabela.
3. Reinicie a API e recarregue o dashboard: sumiu (armazenamento em memória, um *non-goal* declarado no design).
4. Abra o [`tasks.md` do change](../openspec/changes/archive/2026-03-31-add-cfp-feature/tasks.md) e ache cada task no código (há comentários `Task 2.2`, `Task 2.4`).

---

## 🧪 Exercícios

| Exercício | Onde |
| --- | --- |
| Escrever o change que faltou para a feature de eventos | [02 · OpenSpec](./02-openspec.md#-exercício) |
| Fechar os buracos entre teste e produção (pipe global com `whitelist`, teste via HTTP) | [03 · Feature fullstack](./03-feature-fullstack-guiada-por-spec.md#-exercício) |

---

⬅️ Anterior: [Documentação](./README.md) · **➡️ Próximo passo: [01 · Monorepo Nx e contrato compartilhado](./01-monorepo-nx-e-contrato-compartilhado.md)**
