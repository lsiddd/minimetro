//! In-game reference pages; the guide owns no simulation state.
use crate::game::state::GameState;
use bevy::prelude::*;
#[derive(Resource, Debug)]
pub struct Guide {
    pub page: usize,
    pub return_to: GameState,
}
impl Default for Guide {
    fn default() -> Self {
        Self {
            page: 0,
            return_to: GameState::Menu,
        }
    }
}
pub const PAGES: [(&str, &str); 5] = [
    (
        "Conecte as estações",
        "Arraste de uma estação até outra para desenhar uma linha.\nEscolha uma cor na parte inferior ou pelas teclas 1–7.\nPuxe uma ponta para estender a linha. Feche um circuito\nvoltando à primeira estação. Esc cancela o desenho.",
    ),
    (
        "Leve cada forma ao destino",
        "Cada símbolo na fila é um passageiro. Ele procura uma\nestação com a mesma forma. Os trens embarcam até seis\npassageiros e invertem o sentido nas pontas da linha.\nConecte linhas numa estação para permitir baldeações.",
    ),
    (
        "Distribua seus recursos",
        "Arraste o ícone da locomotiva ou vagão até os trilhos.\nCada vagão acrescenta seis lugares. Arraste veículos\nexistentes para redistribuí-los; os passageiros descem\nna próxima estação antes da mudança. Esc cancela.",
    ),
    (
        "Cuide das filas",
        "Uma fila acima da capacidade inicia um círculo cinza.\nEle se preenche em 45 s de superlotação.\nHá mais 2 s de tolerância antes da derrota.\nIntegrações ampliam a estação e aceleram o atendimento.\nTravessias de rios consomem túneis; planeje seu uso.",
    ),
    (
        "Planeje no seu ritmo",
        "Espaço pausa e continua. Tab alterna a velocidade.\nA cada semana, escolha uma melhoria para sua rede.\nN alterna dia e noite; M liga ou desliga o som.\nG abre os dados da rede e suspende a simulação.\nF11 salva GIF; F12 salva uma foto.\nH ou F1 abre este guia. Esc fecha e volta à tela anterior.",
    ),
];
