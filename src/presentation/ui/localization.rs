//! UI localization is applied to actual labels, independently of persisted settings.
use super::*;
use crate::application::settings::{Language, UserPreferences};
const LABELS: &[(&str, &str)] = &[
    (
        "Velocidade · Tab alterna entre 1× e 2×",
        "Speed · Tab switches between 1× and 2×",
    ),
    (
        "Relógio · Clique ou use Espaço para pausar e continuar",
        "Clock · Click or press Space to pause and resume",
    ),
    (
        "Menu · A partida fica suspensa",
        "Menu · Suspends the current game",
    ),
    (
        "Túneis livres · Travessias são usadas ao cruzar a água",
        "Free tunnels · Water crossings use tunnels",
    ),
    (
        "Locomotiva · Arraste até uma linha ou use L para alocar",
        "Locomotive · Drag to a line or press L to deploy",
    ),
    (
        "Vagão · Arraste até um trem ou use C para acoplar",
        "Carriage · Drag to a train or press C to attach",
    ),
    (
        "Recolher trem da linha selecionada · X",
        "Recall a train from the selected line · X",
    ),
    (
        "Integração · Selecione e solte sobre uma estação · I",
        "Interchange · Select and release over a station · I",
    ),
    (
        "Rota inválida: autocruzamento ou mais de quatro linhas no trecho",
        "Invalid route: self-intersection or more than four lines on a segment",
    ),
    ("ROTAS", "ROUTES"),
    ("ADICIONAR", "ADD"),
    ("FORMATO", "SHAPE"),
    ("REMOVER", "REMOVE"),
    ("FLUXO", "FLOW"),
    ("SEG", "MON"),
    ("TER", "TUE"),
    ("QUA", "WED"),
    ("QUI", "THU"),
    ("SEX", "FRI"),
    ("SÁB", "SAT"),
    ("DOM", "SUN"),
    ("SOM", "SOUND"),
    ("MUDO", "MUTED"),
    ("DIA", "DAY"),
    ("NOITE", "NIGHT"),
    ("GUIA", "GUIDE"),
    ("FOTO", "PHOTO"),
    ("DADOS", "DATA"),
    ("CORES I", "COLOURS I"),
    ("CORES II", "COLOURS II"),
    ("MÚSICA", "MUSIC"),
    ("MÍNIMO", "MINIMAL"),
    ("SILENCIOSO", "SILENT"),
    ("PAUSA", "PAUSED"),
    ("EFICIÊNCIA / DIA", "EFFICIENCY / DAY"),
    ("Londres", "London"),
    (
        "Você tem uma nova locomotiva\ndisponível.",
        "You have a new locomotive\navailable.",
    ),
    ("Locomotiva", "Locomotive"),
    ("Clique ou pressione Enter", "Click or press Enter"),
    (
        "Qual novo equipamento você prefere para\no seu metrô?",
        "Which new equipment would you like\nfor your metro?",
    ),
    ("1 ou 2 para escolher", "1 or 2 to choose"),
    ("Eficiência", "Efficiency"),
    ("VAGÃO", "CARRIAGE"),
    ("Carro", "Carriage"),
    ("Túneis", "Tunnels"),
    ("LOCOMOTIVA", "LOCOMOTIVE"),
    ("LOCOMOTIVAS", "LOCOMOTIVES"),
    ("TÚNEIS", "TUNNELS"),
    ("LINHA", "LINE"),
    ("INTEGRAÇÃO", "INTERCHANGE"),
    ("ANTERIOR", "PREVIOUS"),
    ("PRÓXIMA", "NEXT"),
    ("VOLTAR", "BACK"),
    ("PRÉVIA DA CIDADE", "CITY PREVIEW"),
    ("Conecte as estações", "Connect the stations"),
    (
        "Leve cada forma ao destino",
        "Take each shape to its destination",
    ),
    ("Distribua seus recursos", "Distribute your resources"),
    ("Cuide das filas", "Keep an eye on queues"),
    ("Planeje no seu ritmo", "Plan at your own pace"),
    (
        "Arraste de uma estação até outra para desenhar uma linha.\nEscolha uma cor na parte inferior ou pelas teclas 1–7.\nPuxe uma ponta para estender a linha. Feche um circuito\nvoltando à primeira estação. Esc cancela o desenho.",
        "Drag from one station to another to draw a line.\nSelect a colour from the palette or use keys 1–7.\nPull an endpoint to extend the line. Make a loop by\nreturning to the first station. Esc cancels drawing.",
    ),
    (
        "Cada símbolo na fila é um passageiro. Ele procura uma\nestação com a mesma forma. Os trens embarcam até seis\npassageiros e invertem o sentido nas pontas da linha.\nConecte linhas numa estação para permitir baldeações.",
        "Each symbol in the queue is a passenger travelling\nto a station with the same shape. Trains carry up to\nsix passengers and reverse at the ends of the line.\nConnect lines at a station to allow transfers.",
    ),
    (
        "Arraste o ícone da locomotiva ou vagão até os trilhos.\nCada vagão acrescenta seis lugares. Arraste veículos\nexistentes para redistribuí-los; os passageiros descem\nna próxima estação antes da mudança. Esc cancela.",
        "Drag a locomotive or carriage icon onto a track.\nEach carriage adds six seats. Drag existing vehicles\nto reassign them; passengers leave at the next\nstation before the move. Esc cancels.",
    ),
    (
        "Uma fila acima da capacidade inicia um círculo cinza.\nEle se preenche em 45 s de superlotação.\nHá mais 2 s de tolerância antes da derrota.\nIntegrações ampliam a estação e aceleram o atendimento.\nTravessias de rios consomem túneis; planeje seu uso.",
        "A queue above capacity starts a grey circle.\nIt fills after 45 seconds of overcrowding, with\na further 2 seconds to rescue the station.\nInterchanges increase capacity and speed up loading.\nCrossing a river consumes tunnels; plan their use.",
    ),
    (
        "Espaço pausa e continua. Tab alterna a velocidade.\nA cada semana, escolha uma melhoria para sua rede.\nN alterna dia e noite; M liga ou desliga o som.\nG abre os dados da rede e suspende a simulação.\nF11 salva GIF; F12 salva uma foto.\nH ou F1 abre este guia. Esc fecha e volta à tela anterior.",
        "Space pauses and resumes. Tab changes speed.\nEach week, select an upgrade for your network.\nN changes night mode; M toggles sound.\nG opens network data and suspends the simulation.\nF11 saves a GIF; F12 saves a photo.\nH or F1 opens this guide. Esc returns to the previous screen.",
    ),
    (
        "Edite sua rede com calma · Espaço para continuar",
        "Plan your network · Space to resume",
    ),
    (
        "Solte para confirmar · Esc para cancelar",
        "Release to confirm · Esc to cancel",
    ),
    (
        "Redistribuição agendada: aguardando desembarque na próxima estação",
        "Reassignment scheduled: unloading at the next station",
    ),
    (
        "Solte sobre uma estação para criar uma integração · Esc cancela",
        "Release over a station to create an interchange · Esc cancels",
    ),
    (
        "Inclua estações no trecho · Volte para desfazer · Solte para confirmar · Esc cancela",
        "Add stations along the track · Go back to undo · Release to confirm · Esc cancels",
    ),
    (
        "Solte para alocar ou redistribuir · Shift inverte o sentido · Esc cancela",
        "Release to allocate or reassign · Shift reverses direction · Esc cancels",
    ),
    (
        "Solte para acoplar ou redistribuir o vagão · Esc cancela",
        "Release to attach or reassign the carriage · Esc cancels",
    ),
    (
        "Arraste até uma linha, trem ou estoque · Esc cancela",
        "Drag to a line, train or stock · Esc cancels",
    ),
    (
        "Extremo · Linhas só podem crescer pelas pontas · Veículos alocados são permanentes",
        "Extreme · Lines can only grow at their ends · Allocated vehicles are permanent",
    ),
];
pub(super) fn translate(value: String, language: Language) -> String {
    for (pt, en) in LABELS {
        if value == *pt || value == *en {
            return language.text(pt, en).to_owned();
        }
    }
    let prefixes = [
        ("Semana ", "Week "),
        ("GUIA  ", "GUIDE  "),
        ("RECORDE PESSOAL  ", "PERSONAL BEST  "),
    ];
    for (pt, en) in prefixes {
        if let Some(tail) = value.strip_prefix(pt).or_else(|| value.strip_prefix(en)) {
            return format!("{}{tail}", language.text(pt, en));
        }
    }
    value
}
pub(super) fn localize(
    preferences: Res<UserPreferences>,
    mut labels: Query<&mut Text2d, With<ThemeRole>>,
) {
    for mut label in &mut labels {
        if !label.is_changed() && !preferences.is_changed() {
            continue;
        }
        let value = translate(label.0.clone(), preferences.language);
        if label.0 != value {
            label.0 = value;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn visible_home_service_clock_and_guide_labels_round_trip_languages() {
        for (pt, en) in LABELS {
            assert_eq!(translate((*pt).to_owned(), Language::English), *en);
            assert_eq!(translate((*en).to_owned(), Language::Portuguese), *pt);
        }
        assert_eq!(translate("Semana 2".into(), Language::English), "Week 2");
        assert_eq!(translate("42".into(), Language::English), "42");
    }
}
