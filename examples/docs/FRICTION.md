# 배정표 예제 연동 기록

## 공식 SDK로 판별된 결과와 작업 ID 전달

`tests/test_docs_example.py:38`의 응답 모델·`:71`의 `CLAIMS`와 `:133`의
`request`에서 업로드 응답과 Task ID를 읽고 다음 요청에 넘깁니다.
기대 동작은 공식 SDK에서 작업 이름 헤더와 확장 요청·응답 타입을 처리하는 것입니다.
현행 SDK는 사용자 정의 모델과 `name_param = "taskId"`를 쓰면 처리할 수 있고,
이 선언을 예제마다 작성해야 합니다. 공통 클라이언트 논의는
[#51](https://github.com/lsmman/mcp-extensions-kit/issues/51)에 있습니다.

현행 SDK

```python
result = await client.call_tool("issue_allocation", arguments, allow_claimed=True)
status = await client.send_request(
    TaskRequest(method="tasks/get", params={"taskId": result.task_id}),
    ExtensionResult,
)
```

제안 API

```python
result = await extensions.call_tool("issue_allocation", arguments)
status = await extensions.get_task(result.task_id)
```

요청 헤더와 결과 모델을 한곳에서 관리하면 예제는 승인 흐름에 집중할 수 있습니다.

## 모델 메시지와 질문 재실행

`server.py:113`의 `approve` 앞에서 모델 응답을 저장하고, `:124`의
`to_input`은 SDK 인자를 `HumanMessage`로, `:130`의 `to_result`는 그래프
메시지를 SDK의 텍스트와 구조화 결과로 변환합니다. 저장한 모델 설명과 원본 수량은
재시작 후에도 같은 질문에 표시되어야 합니다. 현행 API에서는 질문이 들어 있는 노드가
재개 시 처음부터 실행되므로, 질문을 만들기 전에 종료되는 별도 모델 노드를 둡니다.
`tests/test_docs_example.py:411`의 비교 노드는 읽기 전용 도구 호출 직후와 호출 도중에
같은 질문을 배치합니다. SDK 테스트에서 읽기 횟수 2회, 재실행 전후 첫 메시지의 타입과
내용, 결과의 메시지 2개와 텍스트를 대조합니다.

현행 API

```python
server.graph_tool("issue_allocation", graph, to_input=to_input, to_result=to_result, **options)
```

제안 API

```python
server.graph_tool("issue_allocation", graph, adapter=allocation_messages_adapter, **options)
```

메시지 변환을 별도 어댑터로 공유하면 예제별 변환 중복을 줄일 수 있습니다.
노드 재실행과 승인 이후에 쓰는 순서는 그대로 적용됩니다.

## 직접 쓰는 모델·도구 의존성

`server.py:9`–`:12`에서 모델·메시지·도구 API를 직접 사용합니다. 예제에서 직접 쓰는
패키지가 설치될 것으로 기대합니다. 현재 `langchain-core` 1.8.5는 LangGraph의 전이 의존성으로
잠금 파일에 들어옵니다. 직접 의존성을 선언할지는
[#72](https://github.com/lsmman/mcp-extensions-kit/issues/72)에서 결정합니다.

현행 설치 및 실행

```bash
uv sync --locked
uv run --locked python -m examples.docs.server
```

제안 설치 옵션

```bash
uv sync --locked --extra langchain-examples
uv run --locked --extra langchain-examples python -m examples.docs.server
```

예제에서 직접 쓰는 의존성을 별도 옵션으로 선언하면 기본 키트 설치 범위를 유지하면서
예제가 요구하는 라이브러리를 명시할 수 있습니다.
