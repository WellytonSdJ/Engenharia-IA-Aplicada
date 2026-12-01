# Monorepo Nx e contrato compartilhado — um tipo, dois lados

> Este doc cobre a estrutura do projeto: o monorepo **Nx** e a lib `shared-types`, que dá ao front e ao back o mesmo contrato. Arquivos: [`nx.json`](../nx.json), [`tsconfig.base.json`](../tsconfig.base.json), [`shared-types/`](../shared-types/src/index.ts) e [`frontend/proxy.conf.json`](../frontend/proxy.conf.json).
>
> **Em 30 segundos**
>
> - **Monorepo**: API, front, testes E2E e libs no mesmo repositório, com um `package.json` só.
> - **Nx** organiza isso: cada pasta é um projeto com *targets* (`serve`, `build`, `test`), em boa parte **inferidos** por plugins.
> - A lib `shared-types` exporta `SpeakerDTO`; API e front importam de `@cfp-platform/shared-types`. Mudou o contrato, os dois lados quebram **na compilação**.
> - Para o agente de código, isso é ouro: um lugar só para ler o contrato antes de mexer nos dois lados.

---

## O que é

Num projeto separado em dois repositórios, o front tem a sua `interface Speaker` e o back tem a dele. Um dia alguém renomeia `talkTitle` para `title` no back. O front compila, sobe, e quebra em produção.

**Analogia: o cardápio único do restaurante.** A cozinha (API) e o salão (front) trabalham com o mesmo cardápio impresso. Se o chef muda um prato, muda no cardápio, e os garçons veem na hora. Com dois cardápios, o garçom anota um prato que a cozinha não faz mais.

```text
              shared-types/src/lib/speaker.dto.ts
                     export interface SpeakerDTO
                    ┌────────────┴────────────┐
                    ▼                         ▼
   api/  CreateSpeakerDto implements      frontend/  http.post<SpeakerDTO>(...)
         Omit<SpeakerDTO, 'id'>                      signal<SpeakerDTO[]>([])
```

> ✅ **Checkpoint**: o contrato mora numa lib; front e back importam dela. Divergência vira erro de compilação, não bug em produção.

---

## Como está no projeto

### O contrato

```typescript
// shared-types/src/lib/speaker.dto.ts
export interface SpeakerDTO {
  id: string;
  name: string;
  email: string;
  talkTitle: string;
  isGDE: boolean;
}
```

### O alias que liga tudo

```jsonc
// tsconfig.base.json (trecho)
"paths": {
  "@cfp-platform/shared-types": ["shared-types/src/index.ts"]
}
```

Não é pacote npm publicado: o `paths` do TypeScript faz `import { SpeakerDTO } from '@cfp-platform/shared-types'` apontar para o código-fonte da lib. Todos os projetos estendem esse `tsconfig.base.json`.

### Os dois lados consumindo

```typescript
// api/src/app/create-speaker.dto.ts (trecho)
import { SpeakerDTO } from '@cfp-platform/shared-types';

export class CreateSpeakerDto implements Omit<SpeakerDTO, 'id'> {
```

```typescript
// frontend/src/app/cfp-dashboard/cfp-dashboard.component.ts (trecho)
import { SpeakerDTO } from '@cfp-platform/shared-types';
...
  submissions = signal<SpeakerDTO[]>([]);
```

`Omit<SpeakerDTO, 'id'>` diz: "o corpo da requisição é o speaker **sem** o id" (quem gera o id é o servidor). Se alguém acrescentar um campo obrigatório no `SpeakerDTO`, o `CreateSpeakerDto` para de compilar até ganhar o campo. É o compilador fazendo revisão de contrato.

---

## O Nx em 5 minutos

```text
03-agentes-de-codigo-com-openspec/
├── nx.json              # plugins e defaults do workspace
├── package.json         # UM package.json para tudo
├── api/                 # app NestJS       (project.json)
├── api-e2e/             # testes E2E da API
├── frontend/            # app Angular      (project.json)
├── frontend-e2e/        # testes E2E do front
└── shared-types/        # lib              (project.json)
```

| Conceito Nx | O que é | Exemplo aqui |
| --- | --- | --- |
| **Projeto** | Uma pasta com `project.json` | `api`, `frontend`, `shared-types` |
| **App × lib** | App roda; lib é importada | `frontend` × `shared-types` |
| **Target** | Uma tarefa de um projeto | `nx serve frontend`, `nx test api` |
| **Target inferido** | Criado por um plugin ao ler a config da ferramenta | O plugin do Jest vê `jest.config.cts` e cria `test` |
| **`dependsOn`** | Um target dispara outro antes | `frontend:serve` depende de `api:serve` |
| **Cache** | Não roda de novo o que não mudou | `"cache": true` em `nx.json` |

```jsonc
// frontend/project.json (trecho do target serve)
"dependsOn": ["api:serve"],
"options": {
  "proxyConfig": "frontend/proxy.conf.json"
}
```

```json
// frontend/proxy.conf.json
{
  "/api": {
    "target": "http://localhost:3000",
    "secure": false
  }
}
```

`npx nx serve frontend` sobe a API primeiro e o front depois. No navegador, o front chama `/api/speakers` na **própria** porta 4200, e o dev server repassa para a 3000. Sem CORS em dev, sem URL de API espalhada pelo código.

```text
browser ─► localhost:4200/api/speakers ─► (proxy) ─► localhost:3000/api/speakers ─► NestJS
```

A API, por sua vez, coloca o prefixo global `api` em todas as rotas:

```typescript
// api/src/main.ts (trecho)
  const globalPrefix = 'api';
  app.setGlobalPrefix(globalPrefix);
```

> ✅ **Checkpoint**: `nx serve frontend` = API + front + proxy. O front sempre fala com `/api/...`.

---

## Por que isso importa para o agente de código

| Sem monorepo / sem lib | Com monorepo + `shared-types` |
| --- | --- |
| O agente precisa adivinhar o formato do back | Lê `speaker.dto.ts` e sabe |
| Mudança de contrato = dois PRs em dois repos | Um change, um PR |
| Erro aparece em runtime | Erro aparece no `tsc` |

O design do primeiro change diz isso com todas as letras: "Directly importing the `SpeakerDTO` interface from `@cfp-platform/shared-types` to maintain a single source of truth."

---

## ⚠️ Pegadinhas

- **Interface não valida nada em runtime.** `SpeakerDTO` some depois da compilação. Quem barra um e-mail inválido é o `class-validator` no `CreateSpeakerDto` ([doc 03](./03-feature-fullstack-guiada-por-spec.md)). Tipo compartilhado ≠ validação compartilhada.
- **Lib com lixo do gerador.** `shared-types/src/lib/shared-types.ts` exporta uma função `sharedTypes()` que só devolve uma string. É o exemplo do gerador do Nx, com teste e tudo. Inofensivo, mas é ruído que o agente pode imitar.
- **Esquecer o proxy em produção.** O `proxy.conf.json` só existe no dev server. Em produção, alguém (Nginx, o próprio servidor) precisa fazer o `/api` chegar na API.
- **Dois plugins, mesmo target.** Quando o projeto ganha Cypress ao lado do Playwright, os dois plugins querem criar o target `e2e` (ver [projeto 04](../../04-testes-e2e-com-ia/docs/01-cypress-tradicional-via-openspec.md)).

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| Contrato | [`shared-types/src/lib/speaker.dto.ts`](../shared-types/src/lib/speaker.dto.ts) | `SpeakerDTO` |
| Alias | [`tsconfig.base.json`](../tsconfig.base.json) | `paths` |
| `Omit<..., 'id'>` | [`api/src/app/create-speaker.dto.ts`](../api/src/app/create-speaker.dto.ts) | Corpo sem id |
| Plugins e cache | [`nx.json`](../nx.json) | `plugins`, `targetDefaults` |
| `dependsOn` + proxy | [`frontend/project.json`](../frontend/project.json) | Target `serve` |
| Proxy | [`frontend/proxy.conf.json`](../frontend/proxy.conf.json) | `/api` → 3000 |
| Prefixo global | [`api/src/main.ts`](../api/src/main.ts) | `setGlobalPrefix('api')` |

---

⬅️ Anterior: [00 · Por onde começar](./00-START-HERE.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [02 · OpenSpec](./02-openspec.md)**
