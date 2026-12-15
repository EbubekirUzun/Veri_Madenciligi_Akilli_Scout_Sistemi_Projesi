"""
Zengin örnek (SENTETİK) veri seti üreticisi
==========================================
Gerçek veri erişimi kısıtlı olduğunda veya hızlı test / MVP modunda anında devreye girer.

Tasarım:
  1) Önce her oyuncu için gizli (latent) değişkenler üretilir: mevki, rol arketipi,
     kalite (q), potansiyel, yaş, lig, dakika.
  2) Ardından bu latentlerden sezon istatistikleri simüle edilir. Rol arketipleri
     metrik çarpanları taşıdığı için veride gerçek bir "rol kümesi" yapısı oluşur;
     böylece kümeleme sonuçları sentetik "gerçek rol" (_true_role) ile dışsal
     olarak doğrulanabilir (ARI / NMI).
  3) `generate_next_season` latentleri bir sezon ilerletir (yaş, gelişim, düşüş)
     -> Historical Backtesting için t+1 sezonu.

UYARI: İsimleri gerçek olan oyuncuların (Victor Osimhen, Benjamin Šeško vb.)
istatistikleri de SENTETİKTİR; yalnızca demo / test amaçlıdır. Her satır
`data_source = "sentetik"` ile işaretlenir.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
# Mevki bazlı temel per-90 ortalamaları
# ---------------------------------------------------------------------------
_P90_BASE: dict[str, dict[str, float]] = {
    #                        ST     W     CAM    CM    FB     CB    GK
    "npxg":                [0.40, 0.22, 0.20, 0.07, 0.04, 0.04, 0.0],
    "shots":               [2.80, 2.20, 2.00, 0.90, 0.50, 0.50, 0.0],
    "penalty_area_touches": [5.50, 3.80, 3.00, 1.00, 1.20, 0.90, 0.0],
    "progressive_passes":  [1.50, 3.00, 5.00, 5.50, 4.50, 3.80, 0.30],
    "key_passes":          [0.90, 1.60, 2.10, 1.00, 1.00, 0.30, 0.05],
    "xa":                  [0.10, 0.18, 0.22, 0.08, 0.10, 0.03, 0.005],
    "passes_into_penalty_area": [0.50, 1.30, 1.80, 0.70, 1.00, 0.20, 0.01],
    "progressive_pass_distance": [60, 150, 220, 330, 250, 420, 300],
    "through_balls":       [0.15, 0.25, 0.45, 0.20, 0.10, 0.05, 0.01],
    "crosses_completed":   [0.15, 0.80, 0.40, 0.20, 0.80, 0.05, 0.0],
    "progressive_passes_received": [6.5, 8.5, 6.0, 2.5, 3.5, 0.3, 0.0],
    "successful_take_ons": [0.90, 2.00, 1.60, 0.70, 0.70, 0.25, 0.02],
    "progressive_carries": [1.50, 3.80, 3.00, 1.80, 2.20, 1.00, 0.10],
    "carries_into_penalty_area": [0.60, 1.30, 1.00, 0.30, 0.30, 0.05, 0.0],
    "fouls_drawn":         [1.30, 1.50, 1.50, 1.10, 0.90, 0.50, 0.10],
    "tackles":             [0.60, 1.00, 1.10, 2.20, 2.10, 1.60, 0.05],
    "interceptions":       [0.25, 0.40, 0.50, 1.20, 1.20, 1.40, 0.10],
    "clearances":          [0.60, 0.30, 0.30, 1.00, 1.90, 4.20, 0.80],
    "blocks":              [0.30, 0.40, 0.50, 1.00, 1.20, 1.40, 0.10],
    "att_3rd_ball_recoveries": [1.00, 1.10, 1.00, 0.70, 0.50, 0.10, 0.0],
    "ball_recoveries":     [3.00, 4.00, 4.50, 6.50, 5.50, 5.50, 3.00],
    "aerials_won":         [2.50, 0.60, 0.60, 1.40, 1.20, 3.00, 0.30],
    "errors":              [0.02, 0.02, 0.03, 0.05, 0.05, 0.08, 0.08],
}
_RATE_BASE: dict[str, list[float]] = {
    "sot_ratio":                [38, 35, 35, 30, 28, 28, 0],
    "pass_completion_pct":      [68, 75, 79, 85, 78, 86, 68],
    "long_pass_completion_pct": [45, 48, 52, 62, 55, 63, 42],
    "pass_under_pressure_pct":  [62, 68, 72, 78, 70, 74, 60],
    "take_on_success_pct":      [45, 47, 48, 55, 52, 60, 60],
    "aerial_win_pct":           [48, 35, 35, 50, 50, 63, 80],
    "duels_won_pct":            [45, 48, 48, 54, 54, 60, 60],
}
_GROUP_IDX = {g: i for i, g in enumerate(["ST", "W", "CAM", "CM", "FB", "CB", "GK"])}

# Kalite ile ölçeklenmeyen (stil) metrikleri
_NON_QUALITY = {"errors", "progressive_pass_distance", "clearances", "blocks"}
# Yaşla düşen fiziksel metrikler
_PHYSICAL = {"att_3rd_ball_recoveries", "successful_take_ons", "progressive_carries",
             "progressive_passes_received", "tackles", "carries_into_penalty_area"}

# ---------------------------------------------------------------------------
# Rol arketipleri -> metrik çarpanları ("mult") ve oran kaymaları ("rate")
# İsimler config.ROLE_ARCHETYPES ile birebir aynıdır.
# ---------------------------------------------------------------------------
_ARCHETYPE_EFFECTS: dict[str, dict[str, dict]] = {
    "ST": {
        "Hedef Santrafor": {"mult": {"aerials_won": 1.7, "penalty_area_touches": 1.2, "successful_take_ons": 0.6, "progressive_carries": 0.7}, "rate": {"aerial_win_pct": 7}},
        "Bitirici (Poacher)": {"mult": {"npxg": 1.35, "shots": 1.15, "penalty_area_touches": 1.25, "att_3rd_ball_recoveries": 0.7, "key_passes": 0.8}, "rate": {"sot_ratio": 5}},
        "Presçi Forvet": {"mult": {"att_3rd_ball_recoveries": 1.9, "tackles": 1.6, "ball_recoveries": 1.4, "npxg": 0.9}, "rate": {}},
        "Kurucu / Sahte 9": {"mult": {"key_passes": 1.7, "xa": 1.7, "progressive_passes": 1.8, "progressive_carries": 1.4, "penalty_area_touches": 0.8, "aerials_won": 0.7}, "rate": {"pass_completion_pct": 5}},
        "Derin Koşucu": {"mult": {"progressive_passes_received": 1.5, "successful_take_ons": 1.6, "progressive_carries": 1.5, "aerials_won": 0.8}, "rate": {}},
    },
    "W": {
        "Driplingci Kanat": {"mult": {"successful_take_ons": 1.6, "fouls_drawn": 1.4, "progressive_carries": 1.3}, "rate": {"take_on_success_pct": 5}},
        "İçe Kat Eden Golcü Kanat": {"mult": {"npxg": 1.6, "shots": 1.5, "carries_into_penalty_area": 1.4, "xa": 0.85, "crosses_completed": 0.6}, "rate": {}},
        "Yaratıcı / Ortacı Kanat": {"mult": {"xa": 1.5, "key_passes": 1.5, "crosses_completed": 1.8, "successful_take_ons": 0.8}, "rate": {}},
        "Çalışkan Presçi Kanat": {"mult": {"att_3rd_ball_recoveries": 1.7, "tackles": 1.5, "ball_recoveries": 1.3, "progressive_passes_received": 1.2}, "rate": {}},
    },
    "CAM": {
        "Klasik 10 Numara": {"mult": {"key_passes": 1.5, "xa": 1.5, "through_balls": 1.8, "progressive_passes": 1.3, "successful_take_ons": 0.8}, "rate": {"pass_completion_pct": 3}},
        "Gölge Forvet": {"mult": {"npxg": 1.8, "shots": 1.6, "penalty_area_touches": 1.6, "key_passes": 0.85, "through_balls": 0.7}, "rate": {}},
        "Top Taşıyan 10": {"mult": {"successful_take_ons": 1.7, "progressive_carries": 1.6, "carries_into_penalty_area": 1.4}, "rate": {"take_on_success_pct": 4}},
    },
    "CM": {
        "Derin Oyun Kurucu (Regista)": {"mult": {"progressive_passes": 1.5, "progressive_pass_distance": 1.5, "tackles": 0.8}, "rate": {"long_pass_completion_pct": 7, "pass_completion_pct": 3}},
        "Top Kazanıcı (Ball-Winner)": {"mult": {"tackles": 1.6, "interceptions": 1.5, "ball_recoveries": 1.3, "aerials_won": 1.4, "progressive_passes": 0.75, "key_passes": 0.7}, "rate": {"duels_won_pct": 4}},
        "Box-to-Box": {"mult": {"progressive_carries": 1.6, "npxg": 1.9, "shots": 1.6, "ball_recoveries": 1.15, "penalty_area_touches": 1.8}, "rate": {}},
        "İleri Oyun Kurucu (Mezzala)": {"mult": {"key_passes": 1.8, "xa": 1.8, "passes_into_penalty_area": 1.5, "through_balls": 1.5}, "rate": {}},
    },
    "FB": {
        "Hücum Beki / Kanat Bek": {"mult": {"crosses_completed": 1.7, "xa": 1.6, "progressive_carries": 1.5, "key_passes": 1.4, "successful_take_ons": 1.3, "tackles": 0.85, "clearances": 0.7}, "rate": {}},
        "Savunmacı Bek": {"mult": {"tackles": 1.3, "interceptions": 1.3, "clearances": 1.5, "aerials_won": 1.4, "crosses_completed": 0.6, "xa": 0.6, "progressive_carries": 0.7}, "rate": {"duels_won_pct": 5}},
        "Kurucu (Ters) Bek": {"mult": {"progressive_passes": 1.6, "progressive_pass_distance": 1.4, "crosses_completed": 0.8}, "rate": {"pass_completion_pct": 5}},
    },
    "CB": {
        "Top Oynayan Stoper": {"mult": {"progressive_passes": 1.5, "progressive_pass_distance": 1.5, "progressive_carries": 1.6, "aerials_won": 0.85}, "rate": {"long_pass_completion_pct": 7, "pass_completion_pct": 3}},
        "Hava Hakimi Stoper": {"mult": {"aerials_won": 1.6, "clearances": 1.4, "progressive_passes": 0.75}, "rate": {"aerial_win_pct": 6}},
        "Agresif / Önde Savunan Stoper": {"mult": {"tackles": 1.5, "interceptions": 1.4, "ball_recoveries": 1.3, "progressive_carries": 1.2, "errors": 1.3}, "rate": {}},
    },
    "GK": {
        "Çizgi Kalecisi (Shot-Stopper)": {"mult": {}, "rate": {"save_pct": 4, "_psxg": 0.10}},
        "Süpürücü Kaleci": {"mult": {"sweeper_actions": 1.9}, "rate": {"crosses_stopped_pct": 3}},
        "Oyun Kuran Kaleci": {"mult": {"progressive_passes": 1.8}, "rate": {"pass_completion_pct": 8, "launch_completion_pct": 6}},
    },
}

# Mevki dağılımı (bir takımdaki tipik oran)
_POSITION_MIX = {"ST": 0.15, "LW": 0.07, "RW": 0.07, "CAM": 0.08, "CM": 0.12, "CDM": 0.08,
                 "LB": 0.07, "RB": 0.07, "CB": 0.17, "GK": 0.12}

# ---------------------------------------------------------------------------
# İsim / takım havuzları (kurgusal oyuncular için)
# ---------------------------------------------------------------------------
_NAME_POOLS = {
    "TR": (["Emre", "Burak", "Arda", "Kerem", "Barış", "Ozan", "Yusuf", "Cenk", "Ferdi", "Mert", "Kaan", "Oğuz", "Semih", "Eren", "Abdülkadir"],
           ["Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Aydın", "Öztürk", "Arslan", "Doğan", "Kılıç", "Aslan", "Koç", "Kurt", "Özdemir", "Polat"]),
    "EN": (["Jack", "Harry", "Oliver", "James", "Callum", "Mason", "Jordan", "Reece", "Kieran", "Declan", "Ethan", "Lewis", "Tyler", "Owen", "Jamie"],
           ["Smith", "Walker", "Taylor", "Wright", "Hughes", "Palmer", "Mitchell", "Clarke", "Turner", "Hall", "Ward", "Bennett", "Cole", "Foster", "Reed"]),
    "ES": (["Pablo", "Álvaro", "Sergio", "Iker", "Unai", "Marcos", "Raúl", "Hugo", "Adrián", "Dani", "Javier", "Mikel", "Rubén", "Óscar", "Pedro"],
           ["García", "Martínez", "López", "Sánchez", "Romero", "Navarro", "Torres", "Ruiz", "Moreno", "Ortega", "Herrera", "Vidal", "Castillo", "Molina", "Serrano"]),
    "DE": (["Lukas", "Jonas", "Leon", "Niklas", "Felix", "Florian", "Maximilian", "Tim", "Kai", "Julian", "Moritz", "Jannik", "Paul", "Elias", "Finn"],
           ["Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Becker", "Hoffmann", "Wagner", "Koch", "Richter", "Klein", "Wolf", "Neumann", "Krüger", "Brandt"]),
    "IT": (["Lorenzo", "Matteo", "Federico", "Alessandro", "Riccardo", "Nicolò", "Davide", "Giacomo", "Andrea", "Simone", "Marco", "Tommaso", "Gianluca", "Filippo", "Samuele"],
           ["Rossi", "Russo", "Ferrari", "Esposito", "Bianchi", "Romano", "Colombo", "Ricci", "Marino", "Greco", "Bruno", "Gallo", "Conti", "Costa", "Mancini"]),
    "FR": (["Lucas", "Théo", "Hugo", "Mathis", "Enzo", "Rayan", "Kylian", "Antoine", "Maxence", "Yanis", "Bastien", "Clément", "Noah", "Adrien", "Jules"],
           ["Martin", "Bernard", "Dubois", "Lefèvre", "Moreau", "Laurent", "Girard", "Fournier", "Mercier", "Bonnet", "Lambert", "Fontaine", "Rousseau", "Blanc", "Guérin"]),
    "PT": (["João", "Rafael", "Diogo", "Gonçalo", "Tiago", "Rúben", "Nuno", "Bruno", "Vitinha", "André", "Francisco", "Pedro", "Fábio", "Ricardo", "Tomás"],
           ["Silva", "Santos", "Ferreira", "Pereira", "Oliveira", "Costa", "Rodrigues", "Martins", "Sousa", "Fernandes", "Gomes", "Lopes", "Marques", "Carvalho", "Ribeiro"]),
    "NL": (["Daan", "Sem", "Lars", "Jesse", "Ruben", "Bram", "Thijs", "Milan", "Stijn", "Joey", "Teun", "Jurriën", "Wout", "Luuk", "Noa"],
           ["de Jong", "Jansen", "de Vries", "van Dijk", "Bakker", "Visser", "Smit", "Meijer", "Mulder", "de Boer", "Bos", "Vos", "Peters", "Hendriks", "Dekker"]),
    "NO": (["Erik", "Magnus", "Oskar", "Emil", "Anders", "Henrik", "Sander", "Mathias", "Kristian", "Isak", "Viktor", "Jonas", "Elias", "Sebastian", "Tobias"],
           ["Hansen", "Johansson", "Nielsen", "Larsen", "Andersen", "Pedersen", "Lindqvist", "Berg", "Eriksen", "Holm", "Dahl", "Lund", "Strand", "Nyberg", "Sandberg"]),
    "BR": (["Gabriel", "Matheus", "Vinícius", "Rodrigo", "Gustavo", "Endrick", "Lucas", "Thiago", "Igor", "Caio", "Wesley", "Murilo", "Kauã", "Raphael", "Danilo"],
           ["Souza", "Lima", "Alves", "Barbosa", "Nascimento", "Araújo", "Cardoso", "Teixeira", "Rocha", "Moraes", "Pinto", "Cunha", "Batista", "Freitas", "Dias"]),
    "AR": (["Santiago", "Thiago", "Facundo", "Nicolás", "Agustín", "Franco", "Valentín", "Matías", "Lautaro", "Ezequiel", "Julián", "Tomás", "Enzo", "Gonzalo", "Leandro"],
           ["González", "Fernández", "Gómez", "Díaz", "Álvarez", "Benítez", "Acosta", "Medina", "Sosa", "Ríos", "Ojeda", "Figueroa", "Paredes", "Ledesma", "Correa"]),
    "AF": (["Ibrahim", "Moussa", "Samuel", "Kelechi", "Amadou", "Youssouf", "Chukwuemeka", "Ismaïla", "Kwame", "Abdou", "Seko", "Bamba", "Emmanuel", "Joseph", "Mamadou"],
           ["Diallo", "Traoré", "Koné", "Mensah", "Okafor", "Ndiaye", "Sarr", "Camara", "Adeyemi", "Boateng", "Touré", "Bakayoko", "Onyeka", "Cissé", "Fofana"]),
}
_LEAGUE_NAME_POOL = {
    "ENG": "EN", "ESP": "ES", "GER": "DE", "ITA": "IT", "FRA": "FR", "POR": "PT", "NED": "NL",
    "BEL": "NL", "TUR": "TR", "BRA": "BR", "ARG": "AR", "DEN": "NO", "SWE": "NO", "NOR": "NO",
    "SUI": "DE", "AUT": "DE",
}
_POOL_NATIONALITY = {"TR": "TUR", "EN": "ENG", "ES": "ESP", "DE": "GER", "IT": "ITA", "FR": "FRA",
                     "PT": "POR", "NL": "NED", "NO": "SWE", "BR": "BRA", "AR": "ARG", "AF": "NGA"}
_TEAM_CITIES = {
    "ENG": ["Northbridge", "Kingsport", "Ashford", "Westvale", "Redcliffe", "Harrowgate", "Millbrook", "Eastham"],
    "ESP": ["Valdemar", "San Lorenzo", "Monteluz", "Costa Real", "Villanueva", "Toralba", "Puerto Sol", "Alcarria"],
    "GER": ["Rheinfeld", "Oberstadt", "Neuhafen", "Waldberg", "Sonnental", "Eichenau", "Lindenau", "Kaltbrunn"],
    "ITA": ["Montecalvo", "Valserena", "Portofino Alto", "Castelverde", "Sanpietro", "Rocca Nuova", "Belfiore", "Torrebianca"],
    "FRA": ["Saint-Aubin", "Valmont", "Beaulieu", "Rochemont", "Clairvaux", "Port-Royal", "Montclair", "Villefort"],
    "POR": ["Vila Nova", "Porto Alto", "Ribeira", "Montemar", "Santa Luz", "Alvorada", "Belmonte", "Costa Verde"],
    "NED": ["Westerdam", "Hoogveld", "Zuidmeer", "Oosterwijk", "Nieuwhaven", "Bergdorp", "Lindenburg", "Waalstad"],
    "BEL": ["Brugwijk", "Lievegem", "Montaigu", "Hasselt Oost", "Waterval", "Sint-Pieter", "Leuvenberg", "Namur Sud"],
    "TUR": ["Boğaziçi", "Anadolu", "Karadeniz", "Ege", "Toros", "Marmara", "Kapadokya", "Akdeniz"],
    "BRA": ["Porto Real", "Vila Rica", "Serra Azul", "Rio Claro", "Campo Belo", "Nova Esperança", "Bela Vista", "Santa Cruz"],
    "ARG": ["Río Plata", "San Martín Sur", "Villa Esperanza", "Puerto Andino", "La Pampa", "Mar Azul", "Cerro Alto", "Del Valle"],
    "DEN": ["Nordhavn", "Østerby", "Skovlund", "Fjordby", "Havnstad", "Lyngby Nord", "Søndervig", "Vesterå"],
    "SWE": ["Norrhamn", "Sjöstad", "Björkvik", "Älvsby", "Granholm", "Västerby", "Lindås", "Ekbacka"],
    "NOR": ["Fjellvik", "Nordstrand", "Havøy", "Skogli", "Elvdal", "Bergtun", "Sjøvik", "Lysaker Nord"],
    "SUI": ["Alpstadt", "Seeburg", "Rheintal", "Bergli", "Neuchâtel Ouest", "Lindenhof", "Sonnberg", "Talwil"],
    "AUT": ["Donaustadt", "Alpenburg", "Steinfeld", "Waldviertel", "Seewalchen", "Bergheim", "Murtal", "Ennsdorf"],
}
_TEAM_SUFFIX = {"ENG": "FC", "ESP": "CF", "GER": "SV", "ITA": "Calcio", "FRA": "FC", "POR": "SC",
                "NED": "FC", "BEL": "KV", "TUR": "SK", "BRA": "EC", "ARG": "CA", "DEN": "BK",
                "SWE": "IF", "NOR": "IL", "SUI": "FC", "AUT": "SK"}

# ---------------------------------------------------------------------------
# İsmi gerçek oyuncular (İSTATİSTİKLERİ SENTETİK). Osimhen = referans, diğerleri
# 3 yaş katmanındaki aday profilleri.
# ---------------------------------------------------------------------------
_NAMED_PLAYERS = [
    # --- Referans ---
    dict(player_name="Victor Osimhen", birth_date="1998-12-29", nationality="NGA", team="Galatasaray",
         league="TUR-Süper Lig", primary_position="ST", archetype="Hedef Santrafor", q=0.75, potential=0.0,
         minutes=2450, mv=75_000_000, contract=2029,
         p90={"npxg": 0.66, "shots": 4.0, "penalty_area_touches": 7.8, "aerials_won": 3.1,
              "att_3rd_ball_recoveries": 1.6, "tackles": 0.8, "ball_recoveries": 3.4, "xa": 0.11,
              "key_passes": 0.9, "progressive_passes_received": 8.8, "progressive_carries": 1.9,
              "successful_take_ons": 1.1},
         rate={"aerial_win_pct": 48, "sot_ratio": 41}),
    # --- Genç (<= 23) ---
    dict(player_name="Benjamin Šeško", birth_date="2003-05-31", nationality="SVN", team="Manchester United",
         league="ENG-Premier League", primary_position="ST", archetype="Hedef Santrafor", q=0.35, potential=0.30,
         minutes=2100, mv=70_000_000, contract=2030,
         p90={"npxg": 0.47, "shots": 3.1, "penalty_area_touches": 6.3, "aerials_won": 3.3,
              "att_3rd_ball_recoveries": 1.1, "progressive_passes_received": 7.6, "xa": 0.08},
         rate={"aerial_win_pct": 52}),
    dict(player_name="Santiago Castro", birth_date="2004-09-18", nationality="ARG", team="Bologna",
         league="ITA-Serie A", primary_position="ST", archetype="Presçi Forvet", q=0.25, potential=0.30,
         minutes=1950, mv=30_000_000, contract=2029,
         p90={"npxg": 0.41, "penalty_area_touches": 6.0, "aerials_won": 2.4, "att_3rd_ball_recoveries": 1.7,
              "tackles": 1.0, "progressive_passes_received": 7.2},
         rate={"aerial_win_pct": 44}),
    dict(player_name="Thierno Barry", birth_date="2002-10-21", nationality="FRA", team="Everton",
         league="ENG-Premier League", primary_position="ST", archetype="Hedef Santrafor", q=0.20, potential=0.20,
         minutes=1800, mv=28_000_000, contract=2030,
         p90={"npxg": 0.38, "penalty_area_touches": 5.6, "aerials_won": 3.6, "successful_take_ons": 1.2,
              "att_3rd_ball_recoveries": 1.2, "progressive_passes_received": 7.0},
         rate={"aerial_win_pct": 50}),
    dict(player_name="Felipe Augusto", birth_date="2004-01-23", nationality="BRA", team="Trabzonspor",
         league="TUR-Süper Lig", primary_position="ST", archetype="Derin Koşucu", q=0.30, potential=0.35,
         minutes=1900, mv=14_000_000, contract=2029,
         p90={"npxg": 0.46, "penalty_area_touches": 6.1, "aerials_won": 2.7, "att_3rd_ball_recoveries": 1.3,
              "progressive_passes_received": 8.2, "successful_take_ons": 1.4},
         rate={"aerial_win_pct": 46}),
    dict(player_name="Samu Aghehowa", birth_date="2004-05-05", nationality="ESP", team="Porto",
         league="POR-Primeira Liga", primary_position="ST", archetype="Hedef Santrafor", q=0.45, potential=0.40,
         minutes=2300, mv=55_000_000, contract=2029,
         p90={"npxg": 0.56, "shots": 3.4, "penalty_area_touches": 7.1, "aerials_won": 3.5,
              "att_3rd_ball_recoveries": 1.4, "progressive_passes_received": 8.0},
         rate={"aerial_win_pct": 51}),
    # --- Orta Yaşlı / Prime (24-28) ---
    dict(player_name="Viktor Gyökeres", birth_date="1998-06-04", nationality="SWE", team="Arsenal",
         league="ENG-Premier League", primary_position="ST", archetype="Derin Koşucu", q=0.60, potential=0.0,
         minutes=2500, mv=70_000_000, contract=2030,
         p90={"npxg": 0.55, "penalty_area_touches": 6.9, "aerials_won": 2.2, "att_3rd_ball_recoveries": 1.3,
              "progressive_carries": 2.6, "successful_take_ons": 1.5, "progressive_passes_received": 8.6},
         rate={"aerial_win_pct": 42}),
    dict(player_name="Alexander Isak", birth_date="1999-09-21", nationality="SWE", team="Liverpool",
         league="ENG-Premier League", primary_position="ST", archetype="Derin Koşucu", q=0.55, potential=0.0,
         minutes=1900, mv=120_000_000, contract=2031,
         p90={"npxg": 0.52, "penalty_area_touches": 6.4, "aerials_won": 1.8, "successful_take_ons": 1.6,
              "progressive_passes_received": 8.0},
         rate={"aerial_win_pct": 40}),
    dict(player_name="Dušan Vlahović", birth_date="2000-01-28", nationality="SRB", team="Juventus",
         league="ITA-Serie A", primary_position="ST", archetype="Bitirici (Poacher)", q=0.45, potential=0.0,
         minutes=1850, mv=35_000_000, contract=2026,
         p90={"npxg": 0.54, "shots": 3.6, "penalty_area_touches": 6.6, "aerials_won": 2.8,
              "att_3rd_ball_recoveries": 1.0},
         rate={"aerial_win_pct": 47}),
    dict(player_name="Hugo Ekitiké", birth_date="2002-06-20", nationality="FRA", team="Liverpool",
         league="ENG-Premier League", primary_position="ST", archetype="Derin Koşucu", q=0.50, potential=0.15,
         minutes=2000, mv=85_000_000, contract=2031,
         p90={"npxg": 0.48, "penalty_area_touches": 6.2, "aerials_won": 1.9, "successful_take_ons": 1.8,
              "progressive_carries": 2.5, "progressive_passes_received": 8.1},
         rate={"aerial_win_pct": 41}),
    dict(player_name="Jonathan David", birth_date="2000-01-14", nationality="CAN", team="Juventus",
         league="ITA-Serie A", primary_position="ST", archetype="Bitirici (Poacher)", q=0.40, potential=0.0,
         minutes=1700, mv=40_000_000, contract=2030,
         p90={"npxg": 0.47, "penalty_area_touches": 5.9, "aerials_won": 1.4, "att_3rd_ball_recoveries": 1.3},
         rate={"aerial_win_pct": 38}),
    # --- Yaşlı / Tecrübeli (>= 29) ---
    dict(player_name="Serhou Guirassy", birth_date="1996-03-12", nationality="GUI", team="Borussia Dortmund",
         league="GER-Bundesliga", primary_position="ST", archetype="Hedef Santrafor", q=0.60, potential=0.0,
         minutes=2600, mv=45_000_000, contract=2028,
         p90={"npxg": 0.62, "shots": 3.7, "penalty_area_touches": 7.2, "aerials_won": 3.4,
              "att_3rd_ball_recoveries": 1.2, "progressive_passes_received": 7.4},
         rate={"aerial_win_pct": 50}),
    dict(player_name="Mauro Icardi", birth_date="1993-02-19", nationality="ARG", team="Galatasaray",
         league="TUR-Süper Lig", primary_position="ST", archetype="Bitirici (Poacher)", q=0.35, potential=0.0,
         minutes=1300, mv=6_000_000, contract=2026,
         p90={"npxg": 0.60, "penalty_area_touches": 7.0, "aerials_won": 1.9, "att_3rd_ball_recoveries": 0.6,
              "progressive_passes_received": 5.4},
         rate={"aerial_win_pct": 41}),
    dict(player_name="Romelu Lukaku", birth_date="1993-05-13", nationality="BEL", team="Napoli",
         league="ITA-Serie A", primary_position="ST", archetype="Hedef Santrafor", q=0.35, potential=0.0,
         minutes=1100, mv=12_000_000, contract=2027,
         p90={"npxg": 0.52, "penalty_area_touches": 6.8, "aerials_won": 3.0, "att_3rd_ball_recoveries": 0.8,
              "progressive_passes_received": 6.2},
         rate={"aerial_win_pct": 47}),
    dict(player_name="Álvaro Morata", birth_date="1992-10-23", nationality="ESP", team="Como",
         league="ITA-Serie A", primary_position="ST", archetype="Presçi Forvet", q=0.25, potential=0.0,
         minutes=1500, mv=7_000_000, contract=2027,
         p90={"npxg": 0.42, "penalty_area_touches": 5.8, "aerials_won": 2.6, "att_3rd_ball_recoveries": 1.5,
              "progressive_passes_received": 6.8},
         rate={"aerial_win_pct": 46}),
    dict(player_name="Ciro Immobile", birth_date="1990-02-20", nationality="ITA", team="Bologna",
         league="ITA-Serie A", primary_position="ST", archetype="Bitirici (Poacher)", q=0.15, potential=0.0,
         minutes=900, mv=2_500_000, contract=2027,
         p90={"npxg": 0.50, "penalty_area_touches": 6.0, "aerials_won": 1.5, "att_3rd_ball_recoveries": 0.9},
         rate={"aerial_win_pct": 36}),
]


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _age_at(birth: date, ref: date) -> int:
    return ref.year - birth.year - ((ref.month, ref.day) < (birth.month, birth.day))


def _age_quality_shift(age: float) -> float:
    if age <= 20:
        return -0.14
    if age <= 23:
        return -0.06
    if age <= 29:
        return 0.0
    if age <= 32:
        return -0.05
    return -0.12


def _unique_name(rng: np.random.Generator, pool_key: str, used: set[str]) -> str:
    first, last = _NAME_POOLS[pool_key]
    for _ in range(50):
        name = f"{rng.choice(first)} {rng.choice(last)}"
        if name not in used:
            used.add(name)
            return name
    name = f"{rng.choice(first)} {rng.choice(last)} {len(used)}"
    used.add(name)
    return name


# ---------------------------------------------------------------------------
# 1) Latent oyuncu tablosu
# ---------------------------------------------------------------------------
def _generate_latents(leagues: list[str], players_per_league: int, rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict] = []
    used_names: set[str] = set()
    positions = list(_POSITION_MIX)
    probs = np.array(list(_POSITION_MIX.values()))
    probs = probs / probs.sum()

    for league in leagues:
        prefix = league.split("-")[0]
        coef = config.league_coef(league)
        pool_key = _LEAGUE_NAME_POOL.get(prefix, "EN")
        cities = _TEAM_CITIES.get(prefix, _TEAM_CITIES["ENG"])
        teams = [f"{c} {_TEAM_SUFFIX.get(prefix, 'FC')}" for c in cities]
        for _ in range(players_per_league):
            pos = str(rng.choice(positions, p=probs))
            group = config.position_to_group(pos)
            archetypes = list(_ARCHETYPE_EFFECTS[group])
            age = int(np.clip(round(rng.normal(25.5, 4.2)), 17, 37))
            q = rng.normal(0.0, 0.25) + _age_quality_shift(age) + (coef - 0.85) * 0.35
            potential = rng.normal(0.0, 0.12) if age <= 23 else 0.0
            is_wonderkid = bool(age <= 21 and rng.random() < 0.06)
            if is_wonderkid:
                q += 0.45
                potential += 0.30
            # Yabancı oyuncu oranı ~%30
            nat_key = pool_key if rng.random() > 0.30 else str(rng.choice(list(_NAME_POOLS)))
            birth = config.AGE_REFERENCE_DATE - timedelta(days=int(age * 365.25 + rng.integers(0, 360)))
            rows.append(dict(
                player_name=_unique_name(rng, nat_key, used_names),
                birth_date=birth.isoformat(),
                nationality=_POOL_NATIONALITY[nat_key],
                team=str(rng.choice(teams)),
                league=league,
                primary_position=pos,
                _true_role=str(rng.choice(archetypes)),
                _quality=float(q),
                _potential=float(potential),
                _true_wonderkid=is_wonderkid,
                minutes_played=int(np.clip(rng.normal(1750, 850), 120, 3420)),
                contract_end_year=int(rng.integers(2026, 2032)),
                _p90_override={}, _rate_override={}, _mv_override=None,
            ))

    # İsmi gerçek (istatistikleri sentetik) profiller: yalnızca liglerden biri seçiliyse eklenir
    # (hızlı modda bile Osimhen her zaman havuza dahil edilir).
    for p in _NAMED_PLAYERS:
        if p["league"] not in leagues and p["player_name"] != config.DEFAULT_REFERENCE_PLAYER:
            continue
        rows.append(dict(
            player_name=p["player_name"], birth_date=p["birth_date"], nationality=p["nationality"],
            team=p["team"], league=p["league"], primary_position=p["primary_position"],
            _true_role=p["archetype"], _quality=p["q"], _potential=p["potential"],
            _true_wonderkid=False, minutes_played=p["minutes"], contract_end_year=p["contract"],
            _p90_override=p["p90"], _rate_override=p["rate"], _mv_override=p["mv"],
        ))
    df = pd.DataFrame(rows)
    df.insert(0, "player_id", [f"P{i:05d}" for i in range(1, len(df) + 1)])
    return df


# ---------------------------------------------------------------------------
# 2) Latentlerden sezon istatistiği simülasyonu
# ---------------------------------------------------------------------------
def _simulate_stats(latents: pd.DataFrame, rng: np.random.Generator, season: str) -> pd.DataFrame:
    ref = config.AGE_REFERENCE_DATE
    out_rows: list[dict] = []
    for rec in latents.to_dict("records"):
        pos = rec["primary_position"]
        group = config.position_to_group(pos)
        gi = _GROUP_IDX[group]
        effect = _ARCHETYPE_EFFECTS[group].get(rec["_true_role"], {"mult": {}, "rate": {}})
        q = rec["_quality"]
        age = _age_at(date.fromisoformat(rec["birth_date"]), ref)
        minutes = rec["minutes_played"]
        coef = config.league_coef(rec["league"])

        p90: dict[str, float] = {}
        for metric, bases in _P90_BASE.items():
            base = bases[gi]
            if base == 0:
                p90[metric] = 0.0
                continue
            val = base * effect["mult"].get(metric, 1.0)
            if metric not in _NON_QUALITY:
                val *= np.exp(q)
            if metric in _PHYSICAL and age > 30:
                val *= max(0.6, 1 - 0.04 * (age - 30))
            if metric == "errors":
                val *= np.exp(-q)  # iyi oyuncu daha az hata yapar
            val *= np.exp(rng.normal(0, 0.18))
            p90[metric] = float(val)
        p90.update(rec.get("_p90_override") or {})

        rates: dict[str, float] = {}
        for metric, bases in _RATE_BASE.items():
            base = bases[gi]
            val = base + effect["rate"].get(metric, 0.0) + q * 6 + rng.normal(0, 3.0)
            rates[metric] = float(np.clip(val, 5, 98))
        rates.update(rec.get("_rate_override") or {})

        f = minutes / 90.0
        shots = p90["shots"] * f
        npxg = p90["npxg"] * f
        pens_xg = 0.76 * rng.poisson(0.02 * f) if group in ("ST", "W", "CAM") else 0.0
        xa = p90["xa"] * f
        finishing_skill = np.exp(0.35 * q + rng.normal(0, 0.12))
        goals = int(rng.poisson(max(npxg * finishing_skill, 0.0))) + int(round(pens_xg / 0.76))
        tackles, interceptions, blocks = p90["tackles"] * f, p90["interceptions"] * f, p90["blocks"] * f
        aerials_won = p90["aerials_won"] * f

        row = dict(
            player_id=rec["player_id"], player_name=rec["player_name"], season=season,
            birth_date=rec["birth_date"], age=age, nationality=rec["nationality"],
            team=rec["team"], league=rec["league"], primary_position=pos,
            secondary_positions=_secondary_positions(pos, rng),
            minutes_played=int(minutes), contract_end_year=rec["contract_end_year"],
            goals=goals, assists=int(rng.poisson(max(xa * np.exp(rng.normal(0, 0.15)), 0.0))),
            shots=int(round(shots)), shots_on_target=int(round(shots * rates["sot_ratio"] / 100)),
            xg=round(npxg + pens_xg, 2), npxg=round(npxg, 2),
            xg_per_shot=round(npxg / shots, 3) if shots > 0 else np.nan,
            penalty_area_touches=int(round(p90["penalty_area_touches"] * f)),
            progressive_passes=int(round(p90["progressive_passes"] * f)),
            key_passes=int(round(p90["key_passes"] * f)),
            xa=round(xa, 2), xag=round(xa * rng.uniform(0.85, 1.05), 2),
            passes_into_penalty_area=int(round(p90["passes_into_penalty_area"] * f)),
            pass_completion_pct=round(rates["pass_completion_pct"], 1),
            progressive_pass_distance=int(round(p90["progressive_pass_distance"] * f)),
            through_balls=int(round(p90["through_balls"] * f)),
            crosses_completed=int(round(p90["crosses_completed"] * f)),
            long_pass_completion_pct=round(rates["long_pass_completion_pct"], 1),
            pass_under_pressure_pct=round(rates["pass_under_pressure_pct"], 1),
            progressive_passes_received=int(round(p90["progressive_passes_received"] * f)),
            successful_take_ons=int(round(p90["successful_take_ons"] * f)),
            take_on_success_pct=round(rates["take_on_success_pct"], 1),
            progressive_carries=int(round(p90["progressive_carries"] * f)),
            carries_into_penalty_area=int(round(p90["carries_into_penalty_area"] * f)),
            fouls_drawn=int(round(p90["fouls_drawn"] * f)),
            tackles=int(round(tackles)), interceptions=int(round(interceptions)),
            clearances=int(round(p90["clearances"] * f)),
            att_3rd_ball_recoveries=int(round(p90["att_3rd_ball_recoveries"] * f)),
            ball_recoveries=int(round(p90["ball_recoveries"] * f)),
            defensive_actions=int(round(tackles + interceptions + blocks)),
            aerials_won=int(round(aerials_won)),
            aerial_win_pct=round(rates["aerial_win_pct"], 1),
            duels_won_pct=round(rates["duels_won_pct"], 1),
            errors=int(rng.poisson(p90["errors"] * f)),
        )
        if group == "GK":
            row.update(_simulate_gk(rec, effect, q, f, rng))
        else:
            row.update({c: np.nan for c in config.GK_COUNT_METRICS + config.GK_RATE_METRICS})

        mv = rec.get("_mv_override")
        if mv is None or (isinstance(mv, float) and np.isnan(mv)):
            age_factor = 1.6 if age <= 21 else 1.3 if age <= 23 else 1.0 if age <= 28 else max(0.25, 1 - 0.15 * (age - 28))
            mv = 6e6 * np.exp(2.6 * q + 1.5 * rec["_potential"]) * coef ** 3 * age_factor * np.exp(rng.normal(0, 0.25))
        row["market_value_eur"] = int(round(float(mv) / 50_000) * 50_000)
        row["data_source"] = "sentetik"
        # Gizli doğrulama sütunları (yalnızca sentetik veride bulunur)
        row["_true_role"] = rec["_true_role"]
        row["_true_wonderkid"] = rec["_true_wonderkid"]
        row["_quality"] = rec["_quality"]
        out_rows.append(row)

    df = pd.DataFrame(out_rows)
    # Gerçekçi veri kirliliği: oran metriklerinde ~%2 eksik değer
    for col in ["pass_under_pressure_pct", "long_pass_completion_pct", "duels_won_pct"]:
        mask = rng.random(len(df)) < 0.02
        df.loc[mask, col] = np.nan
    return df


def _simulate_gk(rec: dict, effect: dict, q: float, f: float, rng: np.random.Generator) -> dict:
    rate = effect["rate"]
    shots_faced = 3.8 * f * np.exp(rng.normal(0, 0.15))
    save_pct = float(np.clip(70 + rate.get("save_pct", 0) + q * 8 + rng.normal(0, 3), 50, 88))
    psxg_p90 = rate.get("_psxg", 0.0) + q * 0.25 + rng.normal(0, 0.08)
    return dict(
        saves=int(round(shots_faced * save_pct / 100)),
        save_pct=round(save_pct, 1),
        psxg_minus_ga=round(psxg_p90 * f, 2),
        sweeper_actions=int(round(0.8 * effect["mult"].get("sweeper_actions", 1.0) * np.exp(q + rng.normal(0, 0.2)) * f)),
        crosses_stopped_pct=round(float(np.clip(7 + rate.get("crosses_stopped_pct", 0) + q * 3 + rng.normal(0, 1.5), 1, 20)), 1),
        launch_completion_pct=round(float(np.clip(38 + rate.get("launch_completion_pct", 0) + q * 6 + rng.normal(0, 4), 15, 75)), 1),
    )


def _secondary_positions(pos: str, rng: np.random.Generator) -> str:
    neighbours = {
        "ST": ["CF", "LW", "RW"], "LW": ["RW", "LM", "ST"], "RW": ["LW", "RM", "ST"],
        "CAM": ["CM", "LW", "RW"], "CM": ["CDM", "CAM"], "CDM": ["CM", "CB"],
        "LB": ["LWB", "CB"], "RB": ["RWB", "CB"], "CB": ["CDM", "RB", "LB"], "GK": [],
    }
    options = neighbours.get(pos, [])
    if not options or rng.random() < 0.4:
        return ""
    k = int(rng.integers(1, min(2, len(options)) + 1))
    return ",".join(rng.choice(options, size=k, replace=False).tolist())


# ---------------------------------------------------------------------------
# Genel API
# ---------------------------------------------------------------------------
def generate_sample_dataset(fast_mode: bool = False, leagues: list[str] | None = None,
                            players_per_league: int | None = None, seed: int = config.RANDOM_STATE,
                            return_latents: bool = False):
    """Sentetik sezon veri setini (ham sezon toplamları) döndürür.

    fast_mode=True -> tek lig (config.FAST_MODE_LEAGUES), saniyeler içinde.
    return_latents=True -> (df, latents) döner; latentler backtesting için gereklidir.
    """
    rng = np.random.default_rng(seed)
    if leagues is None:
        leagues = config.FAST_MODE_LEAGUES if fast_mode else list(config.LEAGUES)
    if players_per_league is None:
        players_per_league = (config.SAMPLE_PLAYERS_PER_LEAGUE_FAST if fast_mode
                              else config.SAMPLE_PLAYERS_PER_LEAGUE_FULL)
    latents = _generate_latents(leagues, players_per_league, rng)
    df = _simulate_stats(latents, rng, season=config.SEASON)
    return (df, latents) if return_latents else df


def generate_next_season(latents: pd.DataFrame, seed: int = config.RANDOM_STATE + 1) -> pd.DataFrame:
    """Latentleri bir sezon ilerletip t+1 sezonunu simüle eder (Historical Backtesting).

    Gelişim: genç oyuncular potansiyelleriyle orantılı gelişir, prime oyuncular stabil,
    29+ oyuncular düşüşe geçer. Wonderkid'ler en büyük sıçramayı yapar.
    """
    rng = np.random.default_rng(seed)
    nxt = latents.copy()
    births = pd.to_datetime(nxt["birth_date"])
    ref = pd.Timestamp(config.AGE_REFERENCE_DATE)
    ages = ((ref - births).dt.days / 365.25).astype(float)
    growth = np.where(ages <= 23, 0.06 + 0.8 * nxt["_potential"],
                      np.where(ages <= 28, 0.0, -0.05 - 0.02 * (ages - 29)))
    nxt["_quality"] = nxt["_quality"] + growth + rng.normal(0, 0.06, len(nxt))
    # Bir yıl yaşlandır
    nxt["birth_date"] = (births - pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d")
    nxt["minutes_played"] = np.clip(nxt["minutes_played"] + rng.normal(150, 500, len(nxt)), 120, 3420).astype(int)
    nxt["_mv_override"] = None
    nxt["_p90_override"] = [{} for _ in range(len(nxt))]
    nxt["_rate_override"] = [{} for _ in range(len(nxt))]
    next_season = f"{int(config.SEASON[:2]) + 1:02d}{int(config.SEASON[2:]) + 1:02d}"
    return _simulate_stats(nxt, rng, season=next_season)
