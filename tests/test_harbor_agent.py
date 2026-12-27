"""Offline Harbor entry point checks. No model, Docker, credentials or task files."""

import asyncio
import importlib.util
import json
import sys
import traceback
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rivet import provider


HAS_HARBOR = importlib.util.find_spec('harbor') is not None
MODEL = 'gpt-6.2-sol'
IMPORT_PATH = 'tools.harbor_agent:RivetAgent'
LOGS_DIR = Path(__file__).parent / 'unused-harbor-logs'


def _load_adapter():
    if HAS_HARBOR:
        from tools import harbor_agent
        return harbor_agent

    # Mimic the constructor/preflight dispatch in Harbor 0.31.0. Keep these
    # modules private to this import; never install a fallback BaseAgent.
    class BaseAgent:
        def __init__(self, logs_dir, model_name=None, logger=None, *, extra_env=None,
                     skip_model_parsing=False, **kwargs):
            self.logs_dir, self.model_name = logs_dir, model_name
            self.options = self.parse_options(kwargs, extra_env)

        @classmethod
        def preflight(cls, kwargs=None, env=None):
            cls.parse_options(kwargs, env)

        @classmethod
        def parse_options(cls, kwargs=None, env=None):
            return cls.options_model(**(kwargs or {}))

    modules = {
        'harbor.agents.base': SimpleNamespace(BaseAgent=BaseAgent),
        'harbor.agents.options': SimpleNamespace(AgentOptions=SimpleNamespace),
        'harbor.agents.capabilities': SimpleNamespace(AgentCapabilities=SimpleNamespace),
    }
    spec = importlib.util.find_spec('tools.harbor_agent')
    if spec is None:
        raise AssertionError('tools.harbor_agent is not importable')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


def call(command='python -m unittest', call_id='c1', **changes):
    return {**dict(type='function_call', name='shell', call_id=call_id,
                   arguments=json.dumps({'command': command}), status='completed', id='private-id'),
            **changes}


def message(text='Updated the parser.'):
    return dict(type='message', role='assistant', status='completed',
                content=[dict(type='output_text', text=text)])


def reply(*items, **changes):
    usage = dict(input_tokens=11, output_tokens=7, total_tokens=18,
                 input_tokens_details={'cached_tokens': 3}, output_tokens_details={'reasoning_tokens': 2})
    return {**dict(model=MODEL, status='completed', reasoning={'effort': 'medium'},
                   output=list(items), usage=usage), **changes}


class Environment:
    os = 'linux'
    environment_name = 'cancel-async-tasks'

    def __init__(self, *results):
        self.calls = []
        self.results = iter(results)

    @staticmethod
    def type():
        return 'docker'

    async def exec(self, command, *, timeout_sec):
        self.calls.append((command, timeout_sec))
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        if callable(result):
            return await result()
        return result


class TransportContractTests(unittest.IsolatedAsyncioTestCase):
    """Exercise the checked-in transport, including request encoding and SSE validation."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = _load_adapter()

    def setUp(self):
        self.sent = []
        self.responses = []

        def request(method, path, payload, headers):
            self.assertEqual((method, path), ('POST', '/api/v1/responses'))
            self.sent.append(json.loads(payload))

        def getresponse():
            event = {'type': 'response.completed', 'response': self.responses.pop(0)}
            stream = b'data: ' + json.dumps(event).encode() + b'\n\ndata: [DONE]\n\n'
            return nullcontext(SimpleNamespace(status=200, length=0, read=lambda size: stream[:size]))

        def https(host, port=None, *, timeout):
            self.assertEqual((host, port or 443), ('hollow.invalid', 443))
            return Mock(sock=None, request=request, getresponse=getresponse)

        # Isolate the provider's inputs and HTTP boundary. Exercise its real
        # profile resolution, Client, request serializer and SSE validator.
        env = {'HOLLOW_BASE_URL': 'https://hollow.invalid/api/v1', 'HOLLOW_API_KEY': 'offline-fixture'}
        self.enterContext(patch.object(provider, 'os', SimpleNamespace(environ=env)))
        paths = self.enterContext(patch.object(provider, 'Path'))
        paths.home.side_effect = AssertionError('user config')
        self.enterContext(patch('http.client.HTTPSConnection', https))
        self.enterContext(patch('http.client.HTTPConnection', side_effect=AssertionError('unexpected HTTP')))

    async def test_preflight_and_real_client_complete_a_tool_round_with_hollow_default(self):
        agent_class = self.adapter.RivetAgent
        agent_class.preflight()
        self.assertEqual(provider.MODEL, MODEL)
        agent = agent_class(logs_dir=LOGS_DIR, model_name='hollow/' + MODEL,
                            skip_model_parsing=True, reasoning_effort='default', max_turns=2)
        self.responses = [reply(call()), reply(message('Checks passed.'))]
        del self.responses[1]['reasoning']
        env = Environment(SimpleNamespace(stdout='OK', stderr=None, return_code=0))
        context = SimpleNamespace(metadata=None)
        await agent.setup(env)
        await agent.run('Check the parser.', env, context)
        self.assertEqual(len(self.sent), 2)
        for body in self.sent:
            self.assertEqual(body['model'], MODEL)
            self.assertNotIn('reasoning', body)
            self.assertNotIn('reasoning_effort', body)
        self.assertEqual(env.calls, [('python -m unittest', 45)])
        observation = self.sent[1]['input'][-1]
        self.assertEqual((observation['type'], observation['call_id']), ('function_call_output', 'c1'))
        self.assertEqual(json.loads(observation['output'])['stdout'], 'OK')
        self.assertEqual(agent.final_answer, 'Checks passed.')
        metrics = context.metadata['rivet']
        self.assertEqual(metrics['confirmed_turns'], 2)
        self.assertEqual(metrics['model'], 'hollow/' + MODEL)
        self.assertIsNone(metrics['requested_effort'])
        self.assertIsNone(metrics['observed_effort'])
        self.assertEqual([entry['observed_effort'] for entry in metrics['turn_log']], ['medium', None])
        self.assertEqual((context.n_input_tokens, context.n_output_tokens), (22, 14))

    def test_real_client_validates_model_and_optional_effort(self):
        body = self.adapter._request('Compute 5 + 2.', [], 10, 1, 256, False)
        client = provider.Client()
        for reasoning in ({'effort': 'low'}, {'effort': None}, {}, None):
            with self.subTest(reasoning=reasoning):
                self.responses = [reply(message('7'), reasoning=reasoning)]
                self.assertEqual(client.respond(body, timeout=10)['reasoning'], reasoning)
                self.assertNotIn('reasoning', self.sent[-1])
        for changes, reason in (({'reasoning': {'effort': 42}}, 'response_effort'),
                                ({'reasoning': []}, 'response_effort'),
                                ({'model': 'another-model'}, 'response_model')):
            with self.subTest(changes=changes):
                self.responses = [reply(message('7'), **changes)]
                with self.assertRaises(provider.Failure) as failure:
                    client.respond(body, timeout=10)
                self.assertEqual((failure.exception.kind, failure.exception.reason), ('protocol', reason))
                self.assertNotIn('reasoning', self.sent[-1])

    def test_preflight_rejects_an_incompatible_provider_before_dispatch(self):
        for field, value in (('MODEL', 'other-model'), ('EFFORT', 'medium'), ('EFFORT', 'max')):
            with self.subTest(field=field, value=value), patch.object(provider, field, value):
                with self.assertRaises(ValueError):
                    self.adapter.RivetAgent.preflight()
        self.assertEqual(self.sent, [])


class HarborTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = _load_adapter()

    def setUp(self):
        self.client = Mock()
        self.factory = self.enterContext(patch.object(provider, 'Client', return_value=self.client))
        self.context = SimpleNamespace(metadata={'existing': 'private-context'}, cost_usd=None,
                                       n_input_tokens=None, n_output_tokens=None, n_cache_tokens=None)

    def agent(self, **kwargs):
        return self.adapter.RivetAgent(logs_dir=LOGS_DIR, skip_model_parsing=True, **kwargs)

    @property
    def metrics(self):
        return self.context.metadata['rivet']

    async def test_harbor_setup_execution_continuation_and_minimal_evidence(self):
        for target in ('os.system', 'subprocess.Popen', 'asyncio.create_subprocess_shell',
                       'asyncio.create_subprocess_exec'):
            self.enterContext(patch(target, side_effect=AssertionError('Host execution is forbidden')))
        agent = self.agent(model_name='hollow/' + MODEL, reasoning_effort='default',
                           max_turns=2, command_timeout_sec=6, timeout_sec=60)
        env = Environment(SimpleNamespace(stdout='private-stdout', stderr='private-stderr', return_code=1))
        self.client.respond.side_effect = [
            reply({'type': 'reasoning', 'id': 'private-reasoning'}, message('Interim'), call()),
            reply(message('private-answer')),
        ]
        await agent.setup(environment=env)
        self.factory.assert_not_called()
        self.assertEqual(env.calls, [])
        self.assertIsNone(await agent.run(instruction='private-task', environment=env, context=self.context))
        self.assertEqual(env.calls, [('python -m unittest', 6)])
        first, last = self.client.respond.call_args_list
        for request in (first, last):
            body = request.args[0]
            self.assertEqual(body['model'], MODEL)
            self.assertNotIn('reasoning', body)
            self.assertNotIn('reasoning_effort', body)
            self.assertFalse(body['store'])
            self.assertFalse(body['parallel_tool_calls'])
            self.assertEqual([tool['name'] for tool in body['tools']], ['shell'])
            self.assertTrue(0 < body['max_output_tokens'] <= provider.OUTPUT_TOKENS)
            self.assertTrue(0 < request.kwargs['timeout'] <= 60)
            self.assertNotIn('private-context', json.dumps(body))
            self.assertNotIn(env.environment_name, json.dumps(body))
        self.assertEqual(first.args[0]['input'], [{'role': 'user', 'content': 'private-task'}])
        self.assertEqual(last.args[0]['tool_choice'], 'none')
        _, action, observation = last.args[0]['input']
        self.assertEqual(action, {k: call()[k] for k in ('type', 'name', 'call_id', 'arguments')})
        self.assertEqual((observation['type'], observation['call_id']), ('function_call_output', 'c1'))
        output = json.loads(observation['output'])
        self.assertEqual((output['stdout'], output['stderr'], output['return_code'], output['timed_out']),
                         ('private-stdout', 'private-stderr', 1, False))
        self.assertEqual(agent.final_answer, 'private-answer')
        self.assertEqual(self.context.metadata['existing'], 'private-context')
        self.assertNotIn('private-', json.dumps(self.metrics))
        self.assertNotIn('unittest', json.dumps(self.metrics))
        self.assertEqual((self.context.n_input_tokens, self.context.n_output_tokens,
                          self.context.n_cache_tokens, self.metrics['reasoning_tokens']), (22, 14, 6, 4))
        self.assertIsNone(self.context.cost_usd)
        self.assertTrue(self.metrics['usage_complete'])
        self.assertEqual((self.metrics['observed_model'], self.metrics['observed_effort']), (MODEL, 'medium'))
        first_event, last_event = self.metrics['turn_log']
        self.assertEqual(first_event['return_code'], 1)
        self.assertNotIn('return_code', last_event)
        self.assertEqual([entry['input_tokens'] for entry in self.metrics['turn_log']], [11, 11])
        self.assertEqual([entry['output_tokens'] for entry in self.metrics['turn_log']], [7, 7])
        self.assertEqual(first_event['command_sec'], self.metrics['command_sec'])
        self.assertAlmostEqual(self.metrics['provider_sec'], first_event['provider_sec'] + last_event['provider_sec'])
        self.assertEqual((self.metrics['status'], self.metrics['turns'], self.metrics['commands'],
                          self.metrics['nonzero_exits']), ('answered', 2, 1, 1))
        self.assertGreaterEqual(self.metrics['elapsed_sec'], self.metrics['provider_sec'])
        self.assertGreaterEqual(self.metrics['elapsed_sec'], self.metrics['command_sec'])
        self.assertFalse(LOGS_DIR.exists())

    async def test_history_drops_whole_pairs_and_remaining_output_budget_shrinks(self):
        result = SimpleNamespace(stdout='foo', stderr=None, return_code=0)
        self.client.respond.side_effect = [reply(call(call_id='a')), reply(call(call_id='b')), reply(message())]
        with patch.object(self.adapter, '_HISTORY_CHARS', 30):
            await self.agent(output_budget=64).run('Check.', Environment(result, result), self.context)
        bodies = [args.args[0] for args in self.client.respond.call_args_list]
        self.assertEqual([body['max_output_tokens'] for body in bodies], [64, 57, 50])
        task, second_call, second_result = bodies[-1]['input']
        self.assertEqual(task['content'], 'Check.')
        self.assertEqual([second_call['call_id'], second_result['call_id']], ['b', 'b'])
        self.assertEqual(self.metrics['dropped_rounds'], 1)
        self.assertEqual(self.metrics['confirmed_turns'], 3)

    async def test_recoverable_docker_and_async_timeouts_and_clipped_streams(self):
        env = Environment(RuntimeError('Command timed out after 4 seconds'), TimeoutError('private'),
                          SimpleNamespace(stdout='a' * 100000 + 'tail', stderr=None, return_code=124))
        self.client.respond.side_effect = [reply(call(call_id=f'c{i}')) for i in range(3)] + [
            reply(message(), usage={'input_tokens': 20, 'output_tokens': 2})]
        await self.agent(command_timeout_sec=4).run('Check the data.', env, self.context)
        outputs = [json.loads(args.args[0]['input'][-1]['output'])
                   for args in self.client.respond.call_args_list[1:]]
        for result in outputs[:2]:
            self.assertTrue(result['timed_out'])
            self.assertIsNone(result['return_code'])
            self.assertNotIn('private', json.dumps(result))
        self.assertFalse(outputs[2]['timed_out'])  # 124 can also be a program exit code.
        self.assertEqual(outputs[2]['stderr'], '')
        self.assertTrue(outputs[2]['stdout_truncated'])
        self.assertTrue(outputs[2]['stdout'].endswith('tail'))
        self.assertLess(len(outputs[2]['stdout']), 16384)
        self.assertEqual(self.metrics['command_timeouts'], 2)
        self.assertEqual([event.get('timed_out') for event in self.metrics['turn_log']], [True, True, False, None])
        self.assertEqual(self.context.n_input_tokens, 53)
        self.assertIsNone(self.context.n_cache_tokens)
        self.assertIsNone(self.metrics['reasoning_tokens'])

    async def test_refuse_wrong_model_effort_environment_and_bad_limits_before_inference(self):
        for options in ({'model_name': 'another/model'}, {'reasoning_effort': 'low'},
                        {'max_turns': True}, {'max_turns': 0}, {'timeout_sec': float('nan')},
                        {'command_timeout_sec': 0}, {'output_budget': -1}, {'extra_env': {'X': 'private'}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.agent(**options)
        with self.assertRaises(ValueError):
            self.adapter.RivetAgent.preflight(kwargs={'max_turns': 0})
        agent = self.agent()
        for attr, value in (('type', lambda: 'local'), ('environment_name', 'unreviewed'), ('os', 'windows')):
            env = Environment()
            setattr(env, attr, value)
            with self.assertRaises(ValueError):
                await agent.setup(env)
        with self.assertRaises(ValueError):
            await agent.run('  ', Environment(), self.context)
        self.factory.assert_not_called()

    async def test_invalid_response_never_executes_even_first_call(self):
        cases = [reply(), reply(message(' ')), reply(call(), call(call_id='other')),
                 reply(call(), status='incomplete'), reply(call(), model='another-model'),
                 reply(call(), reasoning={'effort': 42}), reply(call(), usage={}),
                 reply(call(), usage={'input_tokens': False, 'output_tokens': 2}),
                 reply(call(), usage={'input_tokens': 1, 'output_tokens': 0, 'total_tokens': True}),
                 reply(call(), usage={'input_tokens': 1, 'output_tokens': 2, 'total_tokens': 99}),
                 reply(call(), usage={'input_tokens': 1, 'output_tokens': 2,
                                      'input_tokens_details': {'cached_tokens': 3}}),
                 reply(call(), usage={'input_tokens': 1, 'output_tokens': provider.OUTPUT_TOKENS + 1}),
                 reply(call(name='other')), reply(call(call_id='')), reply(call(status='in_progress')),
                 reply(call(arguments='{')), reply(call(arguments='{"command":"x","command":"y"}')),
                 reply(call(arguments='{"command":"x","user":"other"}')), reply(call(arguments='[]')),
                 reply(call(command='\x00')), reply(call(command=' ')), reply(call(command='x' * 100000)),
                 reply(call(command='ls /tests')), reply(call(command='ls /solution')),
                 reply(call(command='ls /logs/verifier'))]
        for index, response in enumerate(cases):
            env = Environment()
            self.client.respond.return_value = response
            with self.subTest(index=index), self.assertRaises(RuntimeError):
                await self.agent().run('Check the parser.', env, self.context)
            self.assertFalse(env.calls)

    async def test_late_or_repeated_calls_do_not_replay_side_effects(self):
        for max_turns in (2, 4):
            env = Environment(SimpleNamespace(stdout=None, stderr=None, return_code=0))
            self.client.respond.side_effect = [reply(call()), reply(call(call_id='c2' if max_turns == 2 else 'c1'))]
            with self.assertRaises(RuntimeError):
                await self.agent(max_turns=max_turns).run('Check the parser.', env, self.context)
            self.assertEqual(len(env.calls), 1)
            self.assertEqual(self.context.n_output_tokens, 14)
            self.assertNotEqual(self.metrics['status'], 'answered')

    async def test_output_budget_does_not_allow_another_command_without_a_continuation(self):
        self.client.respond.return_value = reply(call())
        env = Environment()
        with self.assertRaises(RuntimeError):
            await self.agent(output_budget=7).run('Test the parser.', env, self.context)
        self.assertEqual(self.client.respond.call_args.args[0]['max_output_tokens'], 7)
        self.assertFalse(env.calls)

    async def test_transport_and_environment_failures_are_sanitized_and_usage_is_partial(self):
        for phase in ('provider', 'environment'):
            error = RuntimeError('private diagnostics')
            self.client.respond.side_effect = [reply(call()), error]
            env = Environment(error if phase == 'environment' else
                              SimpleNamespace(stdout=None, stderr=None, return_code=0))
            try:
                await self.agent().run('Test the parser.', env, self.context)
            except RuntimeError as exc:
                self.assertNotIn('private diagnostics', ''.join(traceback.format_exception(exc)))
            else:
                self.fail('Integration failure treated as a completed answer')
            self.assertEqual(self.context.n_input_tokens, 11)
            self.assertEqual(self.metrics['usage_complete'], phase == 'environment')
            self.assertNotIn('private', json.dumps(self.metrics))

    async def test_provider_timeout_produces_no_false_zero_usage(self):
        self.client.respond.side_effect = provider.Failure('timeout', 'private')
        with self.assertRaises(TimeoutError):
            await self.agent().run('Check the parser.', Environment(), self.context)
        self.assertIsNone(self.context.n_input_tokens)
        self.assertIsNone(self.context.n_output_tokens)
        self.assertNotIn('input_tokens', self.metrics['turn_log'][0])
        self.assertNotIn('output_tokens', self.metrics['turn_log'][0])
        self.assertFalse(self.metrics['usage_complete'])
        self.assertEqual(self.metrics['status'], 'timeout')
        self.assertNotIn('private', json.dumps(self.metrics))

    async def test_cancellation_reaches_synchronous_provider_without_blocking_the_loop(self):
        entered, stopped = asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()

        def respond(body, timeout):
            loop.call_soon_threadsafe(entered.set)
            if self.factory.call_args.kwargs['cancel'].wait(3):
                loop.call_soon_threadsafe(stopped.set)
            return reply(call())

        self.client.respond.side_effect = respond
        env = Environment()
        task = asyncio.create_task(self.agent().run('Check the parser.', env, self.context))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(stopped.wait(), 2)
        self.assertEqual(self.metrics['status'], 'cancelled')
        self.assertFalse(self.metrics['usage_complete'])
        self.assertFalse(env.calls)

    async def test_wall_deadline_cancels_environment_and_preserves_usage(self):
        interrupted = asyncio.Event()

        async def pending():
            try:
                await asyncio.Event().wait()
            finally:
                interrupted.set()

        self.client.respond.return_value = reply(call())
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(self.agent(timeout_sec=1).run('Check.', Environment(pending), self.context), 3)
        self.assertTrue(interrupted.is_set())
        self.assertEqual(self.metrics['status'], 'timeout')
        self.assertEqual(self.context.n_output_tokens, 7)
        self.client.respond.assert_called_once()

    @unittest.skipUnless(HAS_HARBOR, 'Harbor is optional; 0.31.0 is required for factory integration')
    async def test_real_harbor_factory_and_context_with_a_synthetic_environment(self):
        from harbor.agents.factory import AgentFactory
        from harbor.environments.base import ExecResult
        from harbor.models.agent.context import AgentContext
        from harbor.models.trial.config import AgentConfig

        config = AgentConfig(name=IMPORT_PATH, model_name='hollow/' + MODEL, skip_model_parsing=True,
                             kwargs={'reasoning_effort': 'default', 'max_turns': 2})
        AgentFactory.run_preflight(config, skip_credential_checks=True)
        agent = AgentFactory.create_agent_from_config(config, logs_dir=LOGS_DIR)
        self.assertEqual(agent.import_path(), IMPORT_PATH)
        self.assertEqual(agent.to_agent_info().name, 'rivet')
        context = AgentContext()
        env = Environment(ExecResult(return_code=0, stdout='ok'))
        self.client.respond.side_effect = [reply(call()), reply(message())]
        await agent.setup(env)
        await agent.run('Check the parser.', env, context)
        self.assertEqual(json.loads(context.model_dump_json())['n_input_tokens'], 22)
