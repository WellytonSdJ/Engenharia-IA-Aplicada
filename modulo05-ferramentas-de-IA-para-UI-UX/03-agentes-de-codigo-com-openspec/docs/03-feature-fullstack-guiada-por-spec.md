# Feature fullstack guiada por spec — cada cenário vira código e teste

> Este doc acompanha o change `add-cfp-feature` (e o `add-cfp-dashboard`) do cenário até o código. Antes, leia [02 · OpenSpec](./02-openspec.md). Angular moderno e ARIA já foram vistos no [projeto 02](../../02-prototipacao-e-design-to-code/docs/02-figma-para-codigo.md); aqui só o que é novo: **NestJS**, `class-validator`, `HttpClient` e estado de envio.
>
> **Em 30 segundos**
>
> - Cenário "e-mail inválido → 400" vira **decorators** no DTO (`@IsEmail`) + `ValidationPipe`: o NestJS devolve 400 sozinho.
> - Cenário "botão desabilitado enquanto envia" vira um signal `submissionStatus` (`idle → loading → success | error`) ligado ao `[disabled]`.
> - Cenário "erro anunciado" vira `role="alert"` + `aria-live`.
> - Cada cenário tem um teste que o prova. E tem um lugar onde o teste prova **menos** do que parece.

---

## O que é

**Analogia: o checklist de vistoria.** O vistoriador não olha "se o carro está bom"; ele confere item a item: farol, pneu, freio. Os cenários WHEN/THEN são esse checklist, e cada um aponta para um pedaço de código e um teste.

| Cenário da spec | Código | Teste |
| --- | --- | --- |
| Valid Submission → 201 + `SpeakerDTO` | `SpeakerController.create` + `SpeakerService.create` | `should pass validation for a valid payload` |
| Missing or Invalid Fields → 400 | decorators em `CreateSpeakerDto` + `ValidationPipe` | `should throw BadRequestException (400)` |
| Initial State → signals vazios + `'idle'` | `CfpSubmissionComponent` | `should have initial signals set correctly` |
| Submitting State → `'loading'` + botão desabilitado | `[disabled]="submissionStatus() === 'loading'"` | `should disable the submit button when status is loading` |
| Form Accessibility → `<label>` + `role="alert"` | template | (revisão; sem teste automático) |

> ✅ **Checkpoint**: se um cenário não tem código **e** teste ligados a ele, a feature não está pronta.

---

## Back-end: NestJS em uma página

Para quem vem do Express/Fastify:

| NestJS | Papel | Arquivo |
| --- | --- | --- |
| `@Controller('speakers')` | Agrupa rotas sob `/speakers` | `speaker.controller.ts` |
| `@Post()` / `@Get()` | Método HTTP da rota | idem |
| `@Body()` | Injeta o corpo da requisição, já tipado | idem |
| `@Injectable()` + construtor | Injeção de dependência: o Nest cria e entrega o service | `speaker.service.ts` |
| `@Module({ controllers, providers })` | Registra quem existe | `app.module.ts` |
| **Pipe** | Transforma/valida a entrada **antes** do handler | `ValidationPipe` |

### O DTO de entrada com validação declarativa

```typescript
// api/src/app/create-speaker.dto.ts
export class CreateSpeakerDto implements Omit<SpeakerDTO, 'id'> {
  @IsNotEmpty()
  @IsString()
  name!: string;

  @IsNotEmpty()
  @IsEmail()
  email!: string;

  @IsNotEmpty()
  @IsString()
  talkTitle!: string;

  @IsNotEmpty()
  @IsBoolean()
  isGDE!: boolean;
}
```

Por que **classe** e não interface? Decorators precisam de algo que exista em runtime. A interface `SpeakerDTO` some na compilação; a classe fica, com os metadados de validação grudados nela.

### O pipe que devolve 400 sozinho

```typescript
// api/src/app/speaker.controller.ts
@Controller('speakers')
export class SpeakerController {
  constructor(private readonly speakerService: SpeakerService) {}

  @Post()
  @UsePipes(new ValidationPipe({ transform: true }))
  create(@Body() createSpeakerDto: CreateSpeakerDto): SpeakerDTO {
    return this.speakerService.create(createSpeakerDto);
  }
```

```text
POST /api/speakers {email: "x"} ─► ValidationPipe ─► class-validator roda os decorators
                                        │ falhou?  ─► 400 { message: ["email must be an email"], ... }
                                        │ passou?  ─► transform: vira instância de CreateSpeakerDto
                                        ▼
                                   create(dto) ─► service ─► 201 + SpeakerDTO
```

`transform: true` converte o JSON cru numa instância de `CreateSpeakerDto`. O handler nunca vê dado inválido.

### O teste do 400

```typescript
// api/src/app/speaker.controller.spec.ts (trecho)
      const validationPipe = new ValidationPipe({ transform: true, whitelist: true });

      const invalidPayload = {
        name: '', // Empty name
        email: 'not-an-email', // Invalid email
        talkTitle: '', // Empty talk title
        isGDE: 'yes', // Invalid boolean
      };

      const metadata = { type: 'body' as const, metatype: CreateSpeakerDto, data: '' };

      await expect(validationPipe.transform(invalidPayload, metadata)).rejects.toThrow(BadRequestException);
```

O teste chama o **pipe** diretamente com o DTO, sem subir HTTP. É rápido e prova que os decorators estão certos. A task 1.5 pedia exatamente "verificar que payloads inválidos resultam em 400".

---

## Front-end: o estado de envio

```typescript
// frontend/src/app/cfp-submission/cfp-submission.component.ts (trecho)
export type SubmissionStatus = 'idle' | 'loading' | 'success' | 'error';
...
  // Form Signals (Task 2.2)
  name = signal('');
  email = signal('');
  talkTitle = signal('');
  isGDE = signal(false);
  submissionStatus = signal<SubmissionStatus>('idle');
  errorMessage = signal<string | null>(null);

  // Submission Logic (Task 2.4)
  async submit() {
    if (this.submissionStatus() === 'loading') return;

    this.submissionStatus.set('loading');
    ...
    this.http.post<SpeakerDTO>('/api/speakers', payload).subscribe({
      next: () => {
        this.submissionStatus.set('success');
        this.resetForm();
      },
      error: (err) => {
        this.submissionStatus.set('error');
        this.errorMessage.set(err.error?.message || 'An unexpected error occurred.');
      }
    });
  }
```

```text
   idle ──submit──► loading ──201──► success (form limpo)
                       └─────4xx/5xx─► error (mensagem da API)
```

Um **union type** de estados em vez de três booleans (`isLoading`, `isSuccess`, `isError`) impede combinações impossíveis, tipo "carregando **e** com erro". E os comentários `(Task 2.2)`, `(Task 2.4)` ligam o código de volta ao `tasks.md`: **rastreabilidade** de novo, agora dentro do código.

```html
<!-- frontend/src/app/cfp-submission/cfp-submission.component.html (trecho) -->
        <button
          type="submit"
          class="submit-btn"
          [disabled]="submissionStatus() === 'loading'"
        >
...
      <div role="alert" aria-live="polite" class="feedback">
        @if (submissionStatus() === "error") {
          <p class="error-msg">
            ⚠ {{ errorMessage() }}
          </p>
        }
      </div>
```

O contêiner com `role="alert"` existe **sempre**; só o conteúdo muda. É assim que leitores de tela percebem a mudança e anunciam.

### O dashboard: os três estados, de novo

```html
<!-- frontend/src/app/cfp-dashboard/cfp-dashboard.component.html (trecho) -->
    @if (isLoading()) {
      <div class="status-box" role="status" aria-busy="true">
    } @else if (error()) {
      <div class="status-box error" role="alert">
        <p>{{ error() }}</p>
        <button class="btn btn-secondary" (click)="fetchSpeakers()">Retry</button>
    } @else if (submissions().length === 0) {
      <div class="status-box">
        <p>No submissions found. Be the first to submit a talk!</p>
    } @else {
```

Loading, erro (com "tentar de novo") e vazio (com chamada para ação): o checklist do [projeto 01](../../01-discovery-e-refinamento/docs/01-refinamento-de-requisitos-com-ia.md#os-3-estados-que-toda-tela-tem-e-todo-ticket-esquece), agora pedido pela spec e implementado pelo agente.

> ✅ **Checkpoint**: spec diz o comportamento; DTO + pipe garantem a entrada; signal de status garante a UI; ARIA garante o anúncio.

---

## ⚠️ Pegadinhas

- **O teste usa um pipe diferente do controller.** O teste cria `ValidationPipe({ transform: true, whitelist: true })`; o controller usa `ValidationPipe({ transform: true })`, **sem** `whitelist`. Em produção, campos extras (`{ ..., "admin": true }`) passam direto para o service e vão parar no objeto salvo. O teste está verde e não pega isso.
- **Testar o pipe não prova a rota.** Se alguém apagar o `@UsePipes` do controller, o teste continua passando. Um teste via HTTP (o `api-e2e/` existe para isso) fecharia o buraco.
- **`async` sem `await`.** `submit()` é `async`, mas usa `subscribe`. Não quebra, mas engana quem lê (e quem testa com `await component.submit()`).
- **`Math.random()` como id.** `Math.random().toString(36).substring(2, 9)` serve para demo; em produção, `crypto.randomUUID()`.

---

## 🧪 Exercício

1. Troque o `@UsePipes(...)` do controller por um pipe **global** em `main.ts` com `whitelist: true, forbidNonWhitelisted: true`. Agora envie um campo extra: o que volta?
2. Escreva um teste em `api-e2e/` que faz `POST /api/speakers` com e-mail inválido e espera 400. Apague o pipe e veja o teste falhar (o do pipe isolado continua verde).
3. O `CfpSubmissionComponent` usa `FormsModule` com `[(ngModel)]` ligado a signals; o `EventRegistrationComponent` usa `ReactiveFormsModule`. Compare os dois: qual mostra mensagem por campo? Qual depende só da API para validar?

---

## Referências no projeto

| Conceito | Arquivo | O que observar |
| --- | --- | --- |
| DTO com decorators | [`api/src/app/create-speaker.dto.ts`](../api/src/app/create-speaker.dto.ts) | Classe, `implements Omit<...>` |
| Controller + pipe | [`api/src/app/speaker.controller.ts`](../api/src/app/speaker.controller.ts) | `@UsePipes`, sem `whitelist` |
| Service em memória | [`api/src/app/speaker.service.ts`](../api/src/app/speaker.service.ts) | Array privado, `Math.random()` |
| Teste do 400 | [`api/src/app/speaker.controller.spec.ts`](../api/src/app/speaker.controller.spec.ts) | Pipe chamado direto, com `whitelist` |
| Estado de envio | [`cfp-submission.component.ts`](../frontend/src/app/cfp-submission/cfp-submission.component.ts) | `SubmissionStatus`, comentários de task |
| ARIA | [`cfp-submission.component.html`](../frontend/src/app/cfp-submission/cfp-submission.component.html) | `role="alert"` sempre presente |
| Teste do front | [`cfp-submission.component.spec.ts`](../frontend/src/app/cfp-submission/cfp-submission.component.spec.ts) | Signals iniciais, botão desabilitado |
| Três estados | [`cfp-dashboard.component.html`](../frontend/src/app/cfp-dashboard/cfp-dashboard.component.html) | loading / erro / vazio / tabela |
| Reactive forms | [`event-registration.component.ts`](../frontend/src/app/event-registration/event-registration.component.ts) | `fb.nonNullable.group`, `Validators.min(1)` |

---

⬅️ Anterior: [02 · OpenSpec](./02-openspec.md) · 🗺️ [Trilha de leitura](./00-START-HERE.md#trilha-de-leitura) · **➡️ Próximo passo: [04 · Glossário](./04-glossario.md)**
