import React, { useState, useEffect } from 'react'
import Card from '../components/Card'

export default function SecurityTraining() {
  const [selectedScenario, setSelectedScenario] = useState('email')
  const [training, setTraining] = useState<any|null>(null)
  const [loading, setLoading] = useState(false)
  const [quizAnswers, setQuizAnswers] = useState<{[key: number]: number}>({})
  const [showResults, setShowResults] = useState(false)

  const scenarios = [
    { id: 'email', label: 'Email Phishing', icon: '📧' },
    { id: 'url', label: 'URL Attacks', icon: '🔗' },
    { id: 'social', label: 'Social Engineering', icon: '👥' },
    { id: 'general', label: 'General Security', icon: '🛡️' }
  ]

  const loadTraining = async (scenarioType: string) => {
    setLoading(true)
    setTraining(null)
    setQuizAnswers({})
    setShowResults(false)
    try {
      const res = await fetch('/api/gemini/generate-training', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({scenario_type: scenarioType})
      })
      if (!res.ok) {
        throw new Error('Failed to load training')
      }
      const data = await res.json()
      setTraining(data.training)
    } catch (e: any) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadTraining(selectedScenario)
  }, [selectedScenario])

  const handleAnswerSelect = (questionIdx: number, answerIdx: number) => {
    setQuizAnswers(prev => ({...prev, [questionIdx]: answerIdx}))
  }

  const calculateScore = () => {
    if (!training?.quiz) return 0
    let correct = 0
    training.quiz.forEach((q: any, idx: number) => {
      if (quizAnswers[idx] === q.correct_answer) {
        correct++
      }
    })
    return Math.round((correct / training.quiz.length) * 100)
  }

  const submitQuiz = () => {
    setShowResults(true)
  }

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div className="text-center mb-8">
        <h1 className="text-4xl font-bold mb-2">🎓 Security Awareness Training</h1>
        <p className="text-gray-400">AI-powered interactive learning modules</p>
      </div>

      {/* Scenario Selector */}
      <Card title="Choose a Training Module">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {scenarios.map(scenario => (
            <button
              key={scenario.id}
              onClick={() => setSelectedScenario(scenario.id)}
              className={`p-4 rounded-lg border-2 transition-all ${
                selectedScenario === scenario.id
                  ? 'border-blue-500 bg-blue-900/30'
                  : 'border-gray-700 hover:border-gray-600'
              }`}
            >
              <div className="text-3xl mb-2">{scenario.icon}</div>
              <div className="text-sm font-medium">{scenario.label}</div>
            </button>
          ))}
        </div>
      </Card>

      {loading && (
        <div className="text-center py-12">
          <div className="inline-block animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500"></div>
          <p className="mt-4 text-gray-400">Generating training content...</p>
        </div>
      )}

      {training && !loading && (
        <>
          {/* Training Overview */}
          <Card title={training.title}>
            <div className="space-y-4">
              <p className="text-gray-300">{training.description}</p>
              
              {training.learning_objectives && (
                <div>
                  <h4 className="font-medium mb-2">📚 Learning Objectives:</h4>
                  <ul className="space-y-1 ml-4">
                    {training.learning_objectives.map((obj: string, idx: number) => (
                      <li key={idx} className="text-gray-400">• {obj}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </Card>

          {/* Scenario */}
          {training.scenario && (
            <Card title="📖 Real-World Scenario">
              <div className="space-y-3">
                <h4 className="font-medium text-lg">{training.scenario.title}</h4>
                <p className="text-gray-300">{training.scenario.description}</p>
                {training.scenario.example && (
                  <div className="p-4 bg-gray-800/50 rounded-md border-l-4 border-yellow-500">
                    <p className="text-sm text-gray-400 mb-1">Example:</p>
                    <p className="text-gray-300">{training.scenario.example}</p>
                  </div>
                )}
              </div>
            </Card>
          )}

          {/* Key Points */}
          {training.key_points && training.key_points.length > 0 && (
            <Card title="💡 Key Takeaways">
              <div className="space-y-4">
                {training.key_points.map((point: any, idx: number) => (
                  <div key={idx} className="p-4 bg-gray-800/50 rounded-md">
                    <h5 className="font-medium text-blue-400 mb-2">{point.point}</h5>
                    <p className="text-sm text-gray-400">{point.explanation}</p>
                  </div>
                ))}
              </div>
            </Card>
          )}

          {/* Best Practices */}
          {training.best_practices && training.best_practices.length > 0 && (
            <Card title="✅ Best Practices">
              <ul className="space-y-2">
                {training.best_practices.map((practice: string, idx: number) => (
                  <li key={idx} className="flex items-start gap-2">
                    <span className="text-green-500 mt-1">✓</span>
                    <span className="text-gray-300">{practice}</span>
                  </li>
                ))}
              </ul>
            </Card>
          )}

          {/* Quiz */}
          {training.quiz && training.quiz.length > 0 && (
            <Card title="📝 Knowledge Check">
              <div className="space-y-6">
                {training.quiz.map((question: any, qIdx: number) => (
                  <div key={qIdx} className="space-y-3">
                    <h4 className="font-medium">
                      {qIdx + 1}. {question.question}
                    </h4>
                    <div className="space-y-2">
                      {question.options.map((option: string, oIdx: number) => {
                        const isSelected = quizAnswers[qIdx] === oIdx
                        const isCorrect = question.correct_answer === oIdx
                        const showAnswer = showResults
                        
                        return (
                          <button
                            key={oIdx}
                            onClick={() => !showResults && handleAnswerSelect(qIdx, oIdx)}
                            disabled={showResults}
                            className={`w-full text-left p-3 rounded-md border-2 transition-all ${
                              showAnswer
                                ? isCorrect
                                  ? 'border-green-500 bg-green-900/30'
                                  : isSelected
                                  ? 'border-red-500 bg-red-900/30'
                                  : 'border-gray-700'
                                : isSelected
                                ? 'border-blue-500 bg-blue-900/30'
                                : 'border-gray-700 hover:border-gray-600'
                            }`}
                          >
                            {option}
                          </button>
                        )
                      })}
                    </div>
                    {showResults && (
                      <div className="p-3 bg-blue-900/20 border border-blue-700 rounded-md text-sm">
                        <p className="text-blue-400 font-medium mb-1">Explanation:</p>
                        <p className="text-gray-300">{question.explanation}</p>
                      </div>
                    )}
                  </div>
                ))}

                {!showResults && Object.keys(quizAnswers).length === training.quiz.length && (
                  <button
                    onClick={submitQuiz}
                    className="w-full px-6 py-3 bg-green-600 hover:bg-green-700 rounded-md font-medium transition-colors"
                  >
                    Submit Quiz
                  </button>
                )}

                {showResults && (
                  <div className="p-6 bg-gradient-to-r from-blue-900/50 to-purple-900/50 rounded-lg border border-blue-700">
                    <h3 className="text-2xl font-bold mb-2">Quiz Results</h3>
                    <p className="text-4xl font-bold text-blue-400">{calculateScore()}%</p>
                    <p className="text-gray-400 mt-2">
                      You got {Object.entries(quizAnswers).filter(([idx, ans]) => 
                        training.quiz[parseInt(idx)].correct_answer === ans
                      ).length} out of {training.quiz.length} correct!
                    </p>
                    <button
                      onClick={() => {
                        setQuizAnswers({})
                        setShowResults(false)
                      }}
                      className="mt-4 px-4 py-2 bg-blue-600 hover:bg-blue-700 rounded-md text-sm"
                    >
                      Retake Quiz
                    </button>
                  </div>
                )}
              </div>
            </Card>
          )}

          {/* Real World Examples */}
          {training.real_world_examples && training.real_world_examples.length > 0 && (
            <Card title="🌍 Real-World Examples">
              <ul className="space-y-2">
                {training.real_world_examples.map((example: string, idx: number) => (
                  <li key={idx} className="text-gray-300 pl-4 border-l-2 border-gray-700">
                    {example}
                  </li>
                ))}
              </ul>
            </Card>
          )}

          {/* Resources */}
          {training.resources && training.resources.length > 0 && (
            <Card title="📚 Additional Resources">
              <ul className="space-y-2">
                {training.resources.map((resource: string, idx: number) => (
                  <li key={idx} className="text-blue-400">
                    • {resource}
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </>
      )}
    </div>
  )
}
