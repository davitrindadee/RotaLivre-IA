import copy
import json
import os
import threading
import time


TEMPO_EXPIRACAO_SESSAO = 30 * 60


class MemorySessionStore:
    """Armazenamento em memoria para desenvolvimento e testes."""

    backend = "memory"

    def __init__(self, ttl=TEMPO_EXPIRACAO_SESSAO):
        self.ttl = ttl
        self._sessoes = {}
        self._expiradas = {}
        self._lock = threading.RLock()

    def save(self, sessao_id, sessao):
        with self._lock:
            agora = time.monotonic()
            self._sessoes[sessao_id] = {
                "dados": copy.deepcopy(sessao),
                "expira_em": agora + self.ttl
            }
            self._expiradas.pop(sessao_id, None)

    def get(self, sessao_id):
        with self._lock:
            registro = self._sessoes.get(sessao_id)

            if registro is None:
                return None

            if time.monotonic() >= registro["expira_em"]:
                del self._sessoes[sessao_id]
                self._expiradas[sessao_id] = (
                    time.monotonic() + self.ttl
                )
                return None

            return copy.deepcopy(registro["dados"])

    def delete(self, sessao_id):
        with self._lock:
            self._sessoes.pop(sessao_id, None)
            self._expiradas.pop(sessao_id, None)

    def cleanup_expired(self):
        agora = time.monotonic()

        with self._lock:
            expiradas = [
                sessao_id
                for sessao_id, registro in self._sessoes.items()
                if agora >= registro["expira_em"]
            ]

            for sessao_id in expiradas:
                del self._sessoes[sessao_id]
                self._expiradas[sessao_id] = agora + self.ttl

            antigas = [
                sessao_id
                for sessao_id, expira_em in self._expiradas.items()
                if agora >= expira_em
            ]

            for sessao_id in antigas:
                del self._expiradas[sessao_id]

        return expiradas

    def was_expired(self, sessao_id):
        with self._lock:
            return sessao_id in self._expiradas

    def expire_now(self, sessao_id):
        with self._lock:
            if sessao_id in self._sessoes:
                self._sessoes[sessao_id]["expira_em"] = (
                    time.monotonic() - 1
                )

    def clear(self):
        with self._lock:
            self._sessoes.clear()
            self._expiradas.clear()

    def is_available(self):
        return True


class RedisSessionStore:
    """Armazenamento compartilhado de sessoes utilizando Redis."""

    backend = "redis"

    def __init__(self, redis_url, ttl=TEMPO_EXPIRACAO_SESSAO):
        import redis

        self.ttl = ttl
        self.prefixo = "rotalivre:sessao:"
        self.client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
            health_check_interval=30
        )

    def _chave(self, sessao_id):
        return f"{self.prefixo}{sessao_id}"

    def _chave_expirada(self, sessao_id):
        return f"{self.prefixo}expirada:{sessao_id}"

    def save(self, sessao_id, sessao):
        conteudo = json.dumps(sessao, ensure_ascii=False)

        self.client.setex(
            self._chave(sessao_id),
            self.ttl,
            conteudo
        )

        self.client.setex(
            self._chave_expirada(sessao_id),
            self.ttl * 2,
            "1"
        )

    def get(self, sessao_id):
        conteudo = self.client.get(self._chave(sessao_id))

        if conteudo is None:
            return None

        try:
            return json.loads(conteudo)
        except json.JSONDecodeError:
            self.delete(sessao_id)
            return None

    def delete(self, sessao_id):
        self.client.delete(
            self._chave(sessao_id),
            self._chave_expirada(sessao_id)
        )

    def cleanup_expired(self):
        return []

    def was_expired(self, sessao_id):
        return bool(
            self.client.exists(self._chave_expirada(sessao_id))
        )

    def expire_now(self, sessao_id):
        self.client.expire(self._chave(sessao_id), 0)

    def clear(self):
        chaves = list(
            self.client.scan_iter(match=f"{self.prefixo}*")
        )
        if chaves:
            self.client.delete(*chaves)

    def is_available(self):
        try:
            return bool(self.client.ping())
        except Exception:
            return False


class UnavailableSessionStore:
    """Impede fallback silencioso para memoria em producao."""

    backend = "unavailable"

    def save(self, sessao_id, sessao):
        raise RuntimeError("Armazenamento de sessoes indisponivel.")

    def get(self, sessao_id):
        raise RuntimeError("Armazenamento de sessoes indisponivel.")

    def delete(self, sessao_id):
        raise RuntimeError("Armazenamento de sessoes indisponivel.")

    def cleanup_expired(self):
        return []

    def was_expired(self, sessao_id):
        return False

    def is_available(self):
        return False


def criar_session_store():
    redis_url = os.getenv("REDIS_URL")

    if redis_url:
        return RedisSessionStore(redis_url)

    if os.getenv("RENDER"):
        return UnavailableSessionStore()

    return MemorySessionStore()
