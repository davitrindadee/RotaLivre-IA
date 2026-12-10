
import unittest

import api.app as app_module
from api.session_store import MemorySessionStore

app = app_module.app




class ArmazenamentoIndisponivel:
    """Simula falhas de comunicacao com o Redis."""

    def is_available(self):
        return False

    def cleanup_expired(self):
        return []

    def save(self, sessao_id, sessao):
        raise RuntimeError("Redis indisponivel.")

    def get(self, sessao_id):
        raise RuntimeError("Redis indisponivel.")

    def was_expired(self, sessao_id):
        raise RuntimeError("Redis indisponivel.")

    def delete(self, sessao_id):
        raise RuntimeError("Redis indisponivel.")

class TestRotaLivreAPI(unittest.TestCase):

    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()
        self.store = MemorySessionStore()
        app_module.session_store = self.store

    def dados_classificacao(self):
        return {
            "tipo_local": "CALCADA",
            "largura_calcada_m": 1.5,
            "inclinacao_graus": 5,
            "rampa": True,
            "piso_tatil": True,
            "piso_regular": True,
            "sinalizacao_acessivel": True,
            "quantidade_relatos": 10,
            "usuarios_distintos": 5
        }

    def enviar_mensagem(self, mensagem, sessao_id=None):
        dados = {"mensagem": mensagem}

        if sessao_id is not None:
            dados["sessao_id"] = sessao_id

        return self.client.post("/api/chatbot", json=dados)

    # TESTES GERAIS

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "online")

    def test_listar_modelos(self):
        response = self.client.get("/api/modelos")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.is_json)
        self.assertEqual(len(response.json["modelos"]), 3)

    def test_rota_inexistente(self):
        response = self.client.get("/rota-inexistente")

        self.assertEqual(response.status_code, 404)
        self.assertIn("erro", response.json)

    # TESTES DE CLASSIFICACAO

    def test_classificacao_com_dados_validos(self):
        response = self.client.post(
            "/api/classificar",
            json=self.dados_classificacao()
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["sucesso"])
        self.assertIn("situacao_acessibilidade", response.json)

    def test_classificacao_com_tipo_invalido(self):
        dados = self.dados_classificacao()
        dados["tipo_local"] = "xyz"

        response = self.client.post(
            "/api/classificar",
            json=dados
        )

        self.assertEqual(response.status_code, 400)

    def test_classificacao_com_campos_ausentes(self):
        response = self.client.post(
            "/api/classificar",
            json={"tipo_local": "CALCADA"}
        )

        self.assertEqual(response.status_code, 400)

    def test_classificacao_com_valores_negativos(self):
        dados = self.dados_classificacao()
        dados["largura_calcada_m"] = -1

        response = self.client.post(
            "/api/classificar",
            json=dados
        )

        self.assertEqual(response.status_code, 400)

    # TESTES DE AGRUPAMENTO

    def test_agrupamento_com_coordenadas_validas(self):
        response = self.client.post(
            "/api/agrupar",
            json={
                "latitude": -23.5505,
                "longitude": -46.6333
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["sucesso"])
        self.assertIn("cluster", response.json)

    def test_agrupamento_com_latitude_invalida(self):
        response = self.client.post(
            "/api/agrupar",
            json={
                "latitude": 100,
                "longitude": -46.6333
            }
        )

        self.assertEqual(response.status_code, 400)

    def test_agrupamento_sem_coordenadas(self):
        response = self.client.post(
            "/api/agrupar",
            json={"latitude": -23.5505}
        )

        self.assertEqual(response.status_code, 400)

    # TESTES DO CHATBOT

    def test_chatbot_com_saudacao(self):
        response = self.enviar_mensagem("Olá")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["intencao"], "saudacao")

    def test_chatbot_com_mensagem_vazia(self):
        response = self.enviar_mensagem("")

        self.assertEqual(response.status_code, 400)

    def test_chatbot_inicia_classificacao(self):
        response = self.enviar_mensagem("Quero classificar local")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["intencao"],
            "solicitar_classificacao"
        )
        self.assertIn("sessao_id", response.json)

    def test_chatbot_cancela_classificacao(self):
        inicio = self.enviar_mensagem("Quero classificar local")
        sessao_id = inicio.json["sessao_id"]

        response = self.enviar_mensagem("cancelar", sessao_id)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["intencao"],
            "classificacao_cancelada"
        )
        self.assertIsNone(self.store.get(sessao_id))

    def test_chatbot_rejeita_sessao_inexistente(self):
        response = self.enviar_mensagem(
            "CALCADA",
            "sessao-inexistente"
        )

        self.assertEqual(response.status_code, 404)

    def test_chatbot_classificacao_direta(self):
        response = self.client.post(
            "/api/chatbot",
            json={
                "mensagem": "Analisar local",
                "dados_local": self.dados_classificacao()
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["sucesso"])
        self.assertIn(
            "analise_classificacao",
            response.json
        )

    # NOVOS TESTES: FLUXO COMPLETO DE CLASSIFICACAO

    def test_chatbot_conclui_classificacao_completa(self):
        inicio = self.enviar_mensagem("Quero classificar local")
        sessao_id = inicio.json["sessao_id"]

        respostas = [
            "CALCADA",
            "1.5",
            "5",
            "sim",
            "sim",
            "sim",
            "sim",
            "10",
            "5"
        ]

        for resposta in respostas:
            resultado = self.enviar_mensagem(resposta, sessao_id)

            self.assertEqual(resultado.status_code, 200)

        self.assertTrue(resultado.json["sucesso"])
        self.assertEqual(
            resultado.json["intencao"],
            "classificacao_concluida"
        )
        self.assertIn(
            "analise_classificacao",
            resultado.json
        )
        self.assertIsNone(self.store.get(sessao_id))

    def test_chatbot_permite_corrigir_resposta_invalida(self):
        inicio = self.enviar_mensagem("Quero classificar local")
        sessao_id = inicio.json["sessao_id"]

        self.enviar_mensagem("CALCADA", sessao_id)

        resposta_invalida = self.enviar_mensagem(
            "texto invalido",
            sessao_id
        )

        self.assertEqual(resposta_invalida.status_code, 200)
        self.assertFalse(resposta_invalida.json["sucesso"])
        self.assertEqual(
            resposta_invalida.json["campo_solicitado"],
            "largura_calcada_m"
        )

        resposta_valida = self.enviar_mensagem("1.5", sessao_id)

        self.assertEqual(resposta_valida.status_code, 200)
        self.assertEqual(
            resposta_valida.json["campo_solicitado"],
            "inclinacao_graus"
        )

    # NOVOS TESTES: FLUXO COMPLETO DE AGRUPAMENTO

    def test_chatbot_conclui_agrupamento_completo(self):
        inicio = self.enviar_mensagem("Quero agrupar locais")
        sessao_id = inicio.json["sessao_id"]

        self.assertEqual(
            inicio.json["campo_solicitado"],
            "latitude"
        )

        latitude = self.enviar_mensagem("-23.5505", sessao_id)

        self.assertEqual(latitude.status_code, 200)
        self.assertEqual(
            latitude.json["intencao"],
            "coletando_agrupamento"
        )
        self.assertEqual(
            latitude.json["campo_solicitado"],
            "longitude"
        )

        resultado = self.enviar_mensagem("-46.6333", sessao_id)

        self.assertEqual(resultado.status_code, 200)
        self.assertTrue(resultado.json["sucesso"])
        self.assertEqual(
            resultado.json["intencao"],
            "agrupamento_concluido"
        )
        self.assertIn("analise_geografica", resultado.json)
        self.assertIsNone(self.store.get(sessao_id))

    def test_chatbot_corrige_coordenada_invalida(self):
        inicio = self.enviar_mensagem("Quero agrupar locais")
        sessao_id = inicio.json["sessao_id"]

        resposta_invalida = self.enviar_mensagem("100", sessao_id)

        self.assertEqual(resposta_invalida.status_code, 200)
        self.assertFalse(resposta_invalida.json["sucesso"])
        self.assertEqual(
            resposta_invalida.json["campo_solicitado"],
            "latitude"
        )

        resposta_valida = self.enviar_mensagem("-23.5505", sessao_id)

        self.assertEqual(resposta_valida.status_code, 200)
        self.assertEqual(
            resposta_valida.json["campo_solicitado"],
            "longitude"
        )

    def test_chatbot_cancela_agrupamento(self):
        inicio = self.enviar_mensagem("Quero agrupar locais")
        sessao_id = inicio.json["sessao_id"]

        response = self.enviar_mensagem("cancelar", sessao_id)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["intencao"],
            "agrupamento_cancelado"
        )
        self.assertIsNone(self.store.get(sessao_id))

    def test_chatbot_agrupamento_direto(self):
        response = self.client.post(
            "/api/chatbot",
            json={
                "mensagem": "Analisar coordenadas",
                "coordenadas": {
                    "latitude": -23.5505,
                    "longitude": -46.6333
                }
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["sucesso"])
        self.assertIn("analise_geografica", response.json)

    # NOVO TESTE: EXPIRACAO DE SESSAO

    def test_chatbot_rejeita_sessao_expirada(self):
        inicio = self.enviar_mensagem("Quero classificar local")
        sessao_id = inicio.json["sessao_id"]

        self.store.expire_now(sessao_id)

        response = self.enviar_mensagem("CALCADA", sessao_id)

        self.assertEqual(response.status_code, 410)
        self.assertIn("erro", response.json)
        self.assertIsNone(self.store.get(sessao_id))


    # TESTES DE INDISPONIBILIDADE DO ARMAZENAMENTO

    def test_redis_indisponivel_ao_iniciar_classificacao(self):
        app_module.session_store = ArmazenamentoIndisponivel()

        response = self.enviar_mensagem(
            "Quero classificar local"
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("erro", response.json)

    def test_redis_indisponivel_ao_iniciar_agrupamento(self):
        app_module.session_store = ArmazenamentoIndisponivel()

        response = self.enviar_mensagem(
            "Quero agrupar locais"
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("erro", response.json)

    def test_redis_indisponivel_ao_continuar_sessao(self):
        inicio = self.enviar_mensagem(
            "Quero classificar local"
        )
        sessao_id = inicio.json["sessao_id"]

        app_module.session_store = ArmazenamentoIndisponivel()

        response = self.enviar_mensagem(
            "CALCADA",
            sessao_id
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn("erro", response.json)

    def test_chatbot_saudacao_sem_redis(self):
        app_module.session_store = ArmazenamentoIndisponivel()

        response = self.enviar_mensagem("Ol\u00e1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["intencao"], "saudacao")

    def test_classificacao_direta_sem_redis(self):
        app_module.session_store = ArmazenamentoIndisponivel()

        response = self.client.post(
            "/api/chatbot",
            json={
                "mensagem": "Analisar local",
                "dados_local": self.dados_classificacao()
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["sucesso"])
        self.assertIn(
            "analise_classificacao",
            response.json
        )

    def test_health_ready_com_redis_indisponivel(self):
        app_module.session_store = ArmazenamentoIndisponivel()

        response = self.client.get("/health/ready")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json["status"], "unhealthy")
        self.assertEqual(
            response.json["componentes"]["armazenamento_sessoes"],
            "unavailable"
        )
