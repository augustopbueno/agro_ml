"""
Testes das partes do pipeline que mais podem quebrar a previsão sem dar erro:
a leitura da planilha do CEPEA e o uso do preço diário sem olhar o futuro.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import atualizar as at  # noqa: E402


def planilha_falsa(datas, formato="%d/%m/%Y", preco="100,00"):
    """Mesmo layout que sai do portal do CEPEA: data, preço em R$ e em US$, com vírgula decimal."""
    return pd.DataFrame({
        "Data": [d.strftime(formato) for d in datas],
        "À vista R$": [preco] * len(datas),
        "À vista US$": ["20,00"] * len(datas),
    })


@pytest.mark.parametrize("commodity", at.COMMODITIES)
def test_planilha_do_repositorio_vira_media_dos_meses_fechados(commodity):
    mensal, diario = at.parse_cepea(at.RAW_DIR / f"cepea_{commodity}.xls", commodity)
    assert diario is not None, "a planilha do repositório deveria ser a diária"
    m = mensal.set_index("data")["preco_rs"]
    assert m.index.is_unique and m.index.is_monotonic_increasing
    assert m.index.min() >= pd.Timestamp(at.INICIO_HISTORICO)
    for mes in m.index[-6:]:
        dias = diario.loc[mes: mes + pd.offsets.MonthEnd(0), "preco_rs"]
        assert abs(m[mes] - dias.mean()) < 0.01
    # nenhum mês da série mensal pode estar depois do último pregão
    assert m.index.max() <= diario.index.max()


def test_mes_sem_todos_os_pregoes_fica_fora_da_serie_mensal(monkeypatch):
    dias = pd.bdate_range("2026-09-01", "2026-11-25")
    monkeypatch.setattr(at, "ler_planilha_cepea", lambda path: planilha_falsa(dias))
    mensal, diario = at.parse_cepea("falso.xls", "soja")
    assert list(mensal["data"]) == [pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01")]
    assert diario.index.max() == pd.Timestamp("2026-11-25")


def test_mes_fechado_no_ultimo_dia_util_entra(monkeypatch):
    # 30/10/2026 é sexta e 31/10 é sábado: outubro está completo
    dias = pd.bdate_range("2026-09-01", "2026-10-30")
    monkeypatch.setattr(at, "ler_planilha_cepea", lambda path: planilha_falsa(dias))
    mensal, _ = at.parse_cepea("falso.xls", "soja")
    assert mensal["data"].max() == pd.Timestamp("2026-10-01")


def test_planilha_mensal_continua_aceita(monkeypatch):
    meses = pd.date_range("2025-01-01", "2026-10-01", freq="MS")
    monkeypatch.setattr(at, "ler_planilha_cepea", lambda path: planilha_falsa(meses, formato="%m/%Y", preco="1.234,56"))
    mensal, diario = at.parse_cepea("falso.xls", "milho")
    assert diario is None
    assert len(mensal) == len(meses)
    assert mensal["preco_rs"].iloc[0] == pytest.approx(1234.56)


@pytest.mark.parametrize("corte", [1, 10, 26, 40])
def test_ancoras_diarias_nao_usam_preco_do_futuro(corte):
    dias = pd.bdate_range("2025-01-01", "2025-12-31")
    serie = pd.Series(np.arange(len(dias), dtype=float), index=dias)  # preço sobe todo dia
    meses = pd.date_range("2025-03-01", "2025-10-01", freq="MS")
    anc = at.ancoras_diarias(serie, meses, corte)
    assert list(anc.index) == list(meses)
    for T, r in anc.iterrows():
        mes = T + pd.DateOffset(months=1)
        limite = min(mes + pd.Timedelta(days=corte - 1), mes + pd.DateOffset(months=1))
        antes = serie[serie.index < limite]
        assert r["ult"] == antes.iloc[-1]
        assert r["agora"] <= antes.iloc[-1] + 1e-9, "a estimativa do mês não pode passar do último preço conhecido"
        assert r["mom10"] == pytest.approx(np.log(antes.iloc[-1] / antes.iloc[-11]))


def test_estimativa_do_mes_em_curso_completa_com_o_ultimo_preco():
    dias = pd.bdate_range("2026-10-01", "2026-11-30")
    serie = pd.Series(100.0, index=dias)
    serie[serie.index >= "2026-11-01"] = 110.0
    anc = at.ancoras_diarias(serie, [pd.Timestamp("2026-10-01")], corte=11)
    # novembro tem 21 dias úteis; até 10/11 fecharam 7, todos a 110, e o resto é completado com 110
    assert anc.loc[pd.Timestamp("2026-10-01"), "agora"] == pytest.approx(110.0)
    assert anc.loc[pd.Timestamp("2026-10-01"), "ult"] == pytest.approx(110.0)
