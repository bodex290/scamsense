/** The seven principles of Stajano and Wilson (2011), in the order the model outputs them. */
export const TACTICS = [
  { id: 'authority', name: 'Pretending to be official', why: 'It uses the name of a bank, company or public body so you will go along with it.', act: 'Contact them yourself using the number on your card or their official website.' },
  { id: 'time', name: 'Rushing you', why: 'It pushes you to act before you have time to think or ask someone.', act: 'Take your time. A real organisation will let you check first.' },
  { id: 'greed', name: 'Offering something good', why: 'It promises money, a refund or a prize to get you to respond.', act: 'If you were not expecting it, treat it as fake until you have checked.' },
  { id: 'kindness', name: 'Playing on your kindness', why: 'It uses a family member or someone in trouble to get your help.', act: 'Call the person on the number you already have for them.' },
  { id: 'herd', name: 'Saying everyone is doing it', why: 'It makes something risky look normal because other people have joined in.', act: 'Other people in the group may be part of the scam.' },
  { id: 'dishonesty', name: 'Asking you to keep it secret', why: 'It asks you to hide something, so nobody can warn you.', act: 'Tell someone you trust before you do anything.' },
  { id: 'distraction', name: 'Distracting you', why: 'It keeps your attention on a problem or a task, away from what it is really asking for.', act: 'Ask what it wants from you: money, a code, or a tap on a link?' },
] as const

export type Tactic = (typeof TACTICS)[number]
