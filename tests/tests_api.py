
import unittest

from api.app import app, sessoes_chatbot


class TestRotaLivreAPI(unittest.TestCase):

    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

        # Evita que uma conversa de outro teste interfira neste.
        sessoes_chatbot.clear()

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
        response = self.client.post(
            "/api/chatbot",
            json={"mensagem": "Olá"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["intencao"], "saudacao")

    def test_chatbot_com_mensagem_vazia(self):
        response = self.client.post(
            "/api/chatbot",
            json={"mensagem": ""}
        )

        self.assertEqual(response.status_code, 400)

    def test_chatbot_inicia_classificacao(self):
        response = self.client.post(
            "/api/chatbot",
            json={"mensagem": "Quero classificar local"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["intencao"],
            "solicitar_classificacao"
        )
        self.assertIn("sessao_id", response.json)

    def test_chatbot_cancela_classificacao(self):
        inicio = self.client.post(
            "/api/chatbot",
            json={"mensagem": "Quero classificar local"}
        )

        sessao_id = inicio.json["sessao_id"]

        response = self.client.post(
            "/api/chatbot",
            json={
                "mensagem": "cancelar",
                "sessao_id": sessao_id
            }
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json["intencao"],
            "classificacao_cancelada"
        )

    def test_chatbot_rejeita_sessao_inexistente(self):
        response = self.client.post(
            "/api/chatbot",
            json={
                "mensagem": "CALCADA",
                "sessao_id": "sessao-inexistente"
            }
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


if __name__ == "__main__":
    unittest.main()
